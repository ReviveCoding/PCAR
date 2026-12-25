"""Fit readouts on frozen Qwen and V features. Training uses both option orders."""

from pathlib import Path
from inputs import find_input, pair_features, paired_rows
import torch as t, torch.nn.functional as F, numpy as np
from torch import nn
import math, os, sys, json, time, hashlib, base64, zlib, gc
from safetensors.torch import load_file
from stream16 import head, Reader, norm, finish, scores, room, sync, sha
from kernel import make, gain
from pcar_common.qwen import fixed_paths
from pcar_common.runtime import capture_backward, snapshot


def enc(a):
    v = a.detach().cpu().float().numpy().astype('<f4')
    assert np.isfinite(v).all()
    return base64.b64encode(zlib.compress(v.tobytes(), 5)).decode()


def log(**d):
    with fn.open('a') as f:
        f.write(json.dumps(d, separators=(',', ':'), allow_nan=False) + '\n')
    print(d['tag'], d.get('seed', ''), d.get('arm', ''), d.get('nll', ''), flush=True)


def ce(z, y):
    return F.binary_cross_entropy_with_logits(z, y, reduction='none')


def load():
    global data, w, h, Y, prior, groups, dev, test, n
    d = Path(sys.argv[1])
    reader = Reader(d)
    w = reader.layer(27)
    h = head(d, reader)
    data = load_file('keys16.safetensors')
    records, meta = json.loads(find_input('tasks16.tmp').read_text())
    assert sha(json.dumps(records).encode()) == meta['input']
    assert json.loads(Path('groups16.json').read_text()) == [
        [k, g, y, len(i)] for k, g, y, i in records
    ]
    assert len(records) == 2304
    assert len(set(tuple(a[3]) for a in records[:1024])) == 1024
    for j in range(0, 2304, 2):
        a, b = records[j : j + 2]
        assert a[:2] == b[:2] and a[2] + b[2] == 1
    assert all(r[0] == 'fit_w' for r in records[:512]) and all(
        r[0] == 'fit_c' for r in records[512:1024]
    )
    addition = paired_rows()
    order = t.arange(2304).view(2, -1).T.flatten()
    more = load_file(str(pair_features()))
    records += [addition[k] for k in order.tolist()]
    assert all(
        a[0] + '_swap' == b[0] and a[1] == b[1] and a[2] + b[2] == 1
        for a, b in zip(records[2304::2], records[2305::2])
    )
    for k in list(data):
        data[k] = t.cat((data[k], more.pop(k).index_select(0, order))).cuda()
    groups = [[a, b, c, len(d)] for a, b, c, d in records]
    n = len(groups)
    assert not {tuple(r[3]) for r in records[:1280]} & {tuple(r[3]) for r in records[1280:]}
    assert data['k'].size(2) == 128 and data['q'].shape[0] == n
    assert t.equal(data['ell'].cpu(), t.tensor([g[-1] - 1 for g in groups]))
    Y = t.tensor([r[2] for r in records], device='cuda', dtype=t.float32)
    cnt = np.zeros(152064)
    ids = np.zeros((n, 128), dtype=np.int64)
    for i, row in enumerate(records):
        if i < 1024:
            cnt[np.unique(row[3])] += 1
        ids[i, : len(row[3])] = row[3]
    prior = t.as_tensor(1.0 - cnt[ids] / 1024, device='cuda', dtype=t.float32)
    dev = t.arange(1024, 1280, device='cuda')
    test = t.arange(1280, n, device='cuda')


def inputs(i):
    return [data[k][i] for k in ('q', 'k', 'v', 'ell')]


def pack(y):
    return t.cat([y(b) for b in t.arange(n, device='cuda').split(64)])


def init():
    global H, VX, HA, original
    original = data['full'].float()

    @t.no_grad()
    def a(b):
        x, u, v = fixed_paths(inputs(b), 'both')
        return x.flatten(1), u, v

    H, VX, HA = [t.cat(c) for c in zip(*[a(b) for b in t.arange(n, device='cuda').split(64)])]
    assert H.shape == (n, 3584)


def frozen(b, x):
    return scores(h, finish(w, data['x'][b], x.bfloat16()))


def lora(b, x, s, r):
    y = data['x'][b] + F.linear(x.bfloat16(), w['self_attn.o_proj.weight'])
    y = (y.float() + (x @ s.reshape(-1))[:, None] * r[None] * 0.1).bfloat16()
    z = norm(y, w['post_attention_layernorm.weight'])

    def lin(a, m):
        return F.linear(a, w['mlp.' + m + '_proj.weight'])

    return scores(h, y + lin(F.silu(lin(z, 'gate')) * lin(z, 'up'), 'down'))


def pair(b, s, m):
    # The CPU tests load this function separately from the checkpoint reader.
    from pcar_common.qwen import last_query_features

    q, k, v, ell = inputs(b)
    return last_query_features(q, k, v, ell, prior[b], s, m, training_head=True)


def order(seed):
    rng = np.random.default_rng(seed)
    # Every batch has 16 WinoGrande and 16 COPA questions, both prompt orders.
    return t.as_tensor(
        np.stack(
            [
                np.column_stack(
                    [
                        rng.permutation(256).reshape(-1, 16),
                        256 + rng.permutation(256).reshape(-1, 16),
                    ]
                )
                for _ in range(64)
            ]
        ).reshape(-1, 32, 1)
        * 2
        + np.arange(2),
        device='cuda',
    ).reshape(-1, 64)


class Stage(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.first = m in ['V', 'HA2', 'T', 'affine']
        par = lambda *sh: nn.Parameter(t.zeros(sh, device='cuda'))
        if self.first:
            self.c = par(1)
            self.b = par(1)
            if m in ('V', 'HA2'):
                self.a = par(168)
        else:
            self.s = par(4, 128, 7)
            self.r = par(3584)
        self.idx = t.arange(64, device='cuda')
        self.params = list(self.parameters())
        self.reset(1)

    def reset(self, seed):
        t.manual_seed(int(seed))
        with t.no_grad():
            for a in self.params:
                a.zero_()
            if self.first:
                self.c.fill_(-2.12)
            else:
                self.s.normal_(0, 0.03)

    def forward(self, b):
        if self.first:
            z = original[b]
            if hasattr(self, 'a'):
                z = frozen(b, H[b] + gain((VX if self.m == 'V' else HA)[b], 0.5 * self.a.tanh()))
            return z * self.c.exp() + (self.b if self.m != 'T' else 0)
        if self.m == 'LoRA':
            return lora(b, W0[b], self.s, self.r) * c0 + b0
        return Z0[b] + (pair(b, self.s, self.m) * self.r.tanh()).sum(-1) / math.sqrt(3584)

    def objective(self, b):
        z = self(b)
        loss = ce(z, Y[b])
        if self.first:
            return loss.mean()
        if self.m in ('skew_ce', 'v15'):
            return loss.mean()
        diff = z - Z0[b]
        err = loss - ce(Z0[b], Y[b])
        return (
            loss.mean()
            + 0.3 * diff.view(-1, 2).mean(-1).square().mean()
            + 0.6 * err.reshape(2, -1).mean(1).amax().relu()
        )

    def graph(self):
        def step():
            self.zero_grad(set_to_none=True)
            loss = self.objective(self.idx)
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.params, 1.0)
            return loss

        self.g, self.j = capture_backward(step)

    def fit(self, seed, lr, steps, cap):
        self.reset(seed)
        opt = t.optim.AdamW(self.params, lr=lr, weight_decay=0.01, fused=True)
        self.idx.copy_(idxs[0])
        self.g.replay()
        opt.step()
        self.reset(seed)
        for z in opt.state.values():
            for x in z.values():
                x.zero_()
        snap = {}
        elapsed = 0
        i = 0
        while i < steps or elapsed <= cap:
            tm = sync()
            for j in range(2):
                self.idx.copy_(idxs[i])
                self.g.replay()
                opt.step()
                i += 1
            elapsed += sync() - tm
            if i == steps:
                snap['fixed'] = (i, elapsed, snapshot(self.params))
            if elapsed <= cap:
                saved = snap['time'][2] if 'time' in snap else None
                snap['time'] = (i, elapsed, snapshot(self.params, saved))
        assert t.isfinite(self.j.detach())
        return snap

    @t.no_grad()
    def evalone(self, state):
        for a, b in zip(self.params, state[2]):
            a.copy_(b)
        z = pack(self)
        return z, float(ce(z[dev], Y[dev]).mean())


def study():
    global idxs, W0, Z0, c0, b0
    a = t.zeros((), device='cuda')
    for seed in [P['pilot']] + P['seeds']:
        idxs = order(seed)
        # Common fitted V and temperatures are frozen before task-robust adapters.
        for m in ('V', 'HA2', 'T', 'affine'):
            net = Stage(m)
            net.graph()
            snap = net.fit(seed, 0.023, 96, 0)
            z, dv = net.evalone(snap['fixed'])
            if m == 'V':
                W0 = H + gain(VX, 0.5 * net.a.detach().tanh())
                c0 = net.c.detach().exp().clone()
                b0 = net.b.detach().clone()
                Z0 = z.detach()
                assert (Z0 - pack(lambda i: frozen(i, W0[i])) * c0 - b0).abs().max() < 0.2
            if seed != P['pilot']:
                log(tag='base', arm=m, seed=seed, nll=dv, y=enc(z[test]), sec=snap['fixed'][1])
            del net
        if seed == P['pilot']:
            selected = {}
        for m in np.random.default_rng(seed).permutation(P['arms']).tolist():
            check = room(2900)
            net = Stage(m)
            net.graph()
            if seed == P['pilot']:
                vals = []
                for lr in P['rates']:
                    res = net.fit(seed, lr, P['steps'], P['cap'])
                    vals.append((net.evalone(res['fixed'])[1], lr))
                selected[m] = min(vals)[1]
                log(tag='dev', arm=m, seed=seed, choice=selected[m], values=vals)
            else:
                res = net.fit(seed, selected[m], P['steps'], P['cap'])
                assert {'fixed', 'time'} == set(res)
                record = {}
                for k in res:
                    z, dv = net.evalone(res[k])
                    record[k] = dict(steps=res[k][0], secs=res[k][1], dev=dv, y=enc(z[test]))
                log(
                    tag='eval',
                    arm=m,
                    seed=seed,
                    lr=selected[m],
                    room=check,
                    npar=sum(a.numel() for a in net.params),
                    rec=record,
                    nll=record['fixed']['dev'],
                )
            del net
            gc.collect()


if __name__ == '__main__':
    t.set_num_threads(1)
    room(7200)
    t.cuda.set_per_process_memory_fraction(0.39)
    t.cuda.set_stream(t.cuda.Stream())
    fn = Path(sys.argv[2])
    if fn.exists():
        raise FileExistsError
    P = dict(
        arms=['skew', 'skew_ce', 'v15', 'sym', 'shift', 'square', 'diff', 'linear', 'LoRA'],
        rates=[0.004, 0.018],
        pilot=16411,
        seeds=[16417, 16421, 16427, 16433],
        steps=96,
        cap=0.45,
    )
    load()
    init()
    log(
        tag='setup',
        plan=P,
        source=sha(Path(__file__).read_bytes()),
        groups=groups[1280:],
        frozen=enc(original[test]),
        room=room(2900),
        torch=t.__version__,
    )
    study()
    log(tag='end', peak=t.cuda.max_memory_allocated())
