"""Fit the readout and the worst-group penalty on disjoint training samples."""

import head16 as M
from head16 import t, np, Path, sys, sha, room, log, enc, ce, pack, gc, sync, math


class Stage(M.Stage):
    def __init__(self, m):
        super().__init__(m)
        if not self.first:
            self.idx = t.arange(128, device='cuda')

    def forward(self, b):
        if '_' not in self.m:
            return super().forward(b)
        return M.Z0[b] + extra(self, b, M.Z0[b])

    def objective(self, b):
        if self.first:
            return super().objective(b)
        z = self(b)
        loss = ce(z, M.Y[b])
        d = z - M.Z0[b]
        err = loss[64:] - ce(M.Z0[b[64:]], M.Y[b[64:]])
        return (
            loss[:64].mean()
            + 0.3 * d[:64].view(-1, 2).mean(-1).square().mean()
            + 0.6 * err.reshape(2, -1).mean(1).amax().relu()
        )


def extra(net, b, z):
    # The gain variant rescales the margin. The mixed variant can also change its sign.
    name, kind = net.m.split('_') if '_' in net.m else (net.m, 'normal')
    h = M.pair(b, net.s, name) * net.r.tanh()
    if kind == 'gain':
        return z * t.expm1(0.5 * (h.sum(-1) / math.sqrt(3584)).tanh())
    if kind == 'mixed':
        a, g = h.reshape(len(b), -1, 2).sum(1).unbind(-1)
        return (a + z.tanh() * g) / math.sqrt(3584)
    return h.sum(-1) / math.sqrt(3584)


@t.no_grad()
def bench(net):
    # Timing starts from cached Q/K/V and includes the shared V readout.
    b = t.zeros(1, dtype=t.long, device='cuda')

    def f():
        x, u = M.make(M.inputs(b), M.prior[b], None, 'v')
        w = x.flatten(1) + M.gain(u, weight)
        if net.m == 'LoRA':
            return M.lora(b, w, net.s, net.r) * M.c0 + M.b0
        z = M.frozen(b, w) * M.c0 + M.b0
        if net.m == 'V':
            return z
        return z + extra(net, b, z)

    for i in range(4):
        x = f()
    sync()
    g = t.cuda.CUDAGraph()
    with t.cuda.graph(g, stream=t.cuda.current_stream()):
        y = f()
    g.replay()
    assert t.allclose(x, y, atol=0.05)
    vals = []
    for _ in range(7):
        st = sync()
        for i in range(20):
            g.replay()
        vals.append((sync() - st) * 50)
    return vals


if __name__ == '__main__':
    t.set_num_threads(1)
    room(8200)
    t.cuda.set_per_process_memory_fraction(0.38)
    t.cuda.set_stream(t.cuda.Stream())
    M.fn = Path('guard16.jsonl')
    if M.fn.exists():
        raise FileExistsError
    P = dict(
        arms=[
            'skew',
            'square',
            'v15',
            'LoRA',
            'linear',
            'skew_gain',
            'square_gain',
            'skew_mixed',
            'square_mixed',
            'linear_mixed',
        ],
        lr=0.004,
        seeds=[16417, 16421, 16427, 16433],
        steps=96,
        cap=0.45,
    )
    M.load()
    M.init()
    log(
        tag='setup',
        plan=P,
        source=sha(Path(__file__).read_bytes()),
        groups=M.groups[1280:],
        frozen=enc(M.original[M.test]),
    )
    assert all(x[0] == 'dev_w' for x in M.groups[1024:1152]) and all(
        x[0] == 'dev_c' for x in M.groups[1152:1280]
    )
    hold = t.cat([t.arange(1024, 1088), t.arange(1152, 1216)]).cuda()
    M.dev = t.cat([t.arange(1088, 1152), t.arange(1216, 1280)]).cuda()
    for seed in P['seeds']:
        room(3000)
        M.idxs = M.order(seed)
        net = Stage('V')
        net.graph()
        res = net.fit(seed, 0.023, 96, 0)['fixed']
        z, dv = net.evalone(res)
        weight = 0.5 * net.a.detach().tanh()
        M.W0 = M.H + M.gain(M.VX, weight)
        M.c0 = net.c.detach().exp().clone()
        M.b0 = net.b.detach().clone()
        M.Z0 = z.detach()
        log(tag='base', arm='V', seed=seed, nll=dv, y=enc(z[M.test]), sec=res[1], lat=bench(net))
        del net
        M.idxs = t.cat(
            [
                M.idxs,
                hold.view(2, 2, 32).transpose(0, 1).reshape(2, 64).repeat(len(M.idxs) // 2, 1),
            ],
            1,
        )
        for m in np.random.default_rng(seed).permutation(P['arms']).tolist():
            room(3000)
            net = Stage(m)
            net.graph()
            res = net.fit(seed, P['lr'], P['steps'], P['cap'])
            rec = {}
            for key in ['time', 'fixed']:
                state = res[key]
                z, dv = net.evalone(state)
                rec[key] = dict(steps=state[0], secs=state[1], dev=dv, y=enc(z[M.test]))
            log(
                tag='eval',
                arm=m,
                seed=seed,
                npar=sum(v.numel() for v in net.parameters()),
                rec=rec,
                lat=bench(net),
                nll=dv,
            )
            del net
            gc.collect()
    log(tag='end', peak=t.cuda.max_memory_allocated())
