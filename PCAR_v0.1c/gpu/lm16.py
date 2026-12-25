import sys, hashlib, gc, json
from pathlib import Path
from inputs import inputs
import torch as t, numpy as np
import torch.nn.functional as F
from c4 import Model
from books import data
from pcar_common.backbone import c4_residual, local_attention
from pcar_common.books import body_tensor
from pcar_common.runtime import capture_backward, sync, wait_for_gpu, ReplayWindows, snapshot


def check(minfree=6300):
    return wait_for_gpu(minfree, 84, attempts=180, delay=3)


def diff(k, v, q, p, mode):
    return c4_residual(
        q, k, v, p, mode if mode in ('center', 'energy', 'diff', 'sum', 'free') else 'v15'
    )


class PCAR(Model):
    def setup(self, arm):
        a, self.mode = arm.split('/')
        self.scale = float(a)
        self.prepare('c4/none' if self.mode in ('none', 'short') else 'c4/pair')
        if self.mode == 'free':
            for l in self.layers:
                if hasattr(l, 'gamma'):
                    l.gamma = t.nn.Parameter(
                        t.stack(
                            [
                                l.gamma.detach() * s
                                for s in (1.0, -1 / 3, -1 / 3, -1 / 3, -1 / 3, -1 / 3, -1 / 3)
                            ]
                        )
                    )
        return self

    def forward(self, ids, off=0, cut=False):
        x = self.embed(ids, off, self.scale) * self.d**0.5
        for i, l in enumerate(self.layers):
            if i % 4 == 3:
                q, k, v = l.heads(x)
                if self.mode == 'short':
                    z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    z = local_attention(q, k, v, 128)
            else:
                correct = hasattr(l, 'gamma') and not cut
                z = (
                    l.relation(x, 'center')
                    if correct and self.mode == 'center' and l._fused_relation
                    else None
                )
                if z is None:
                    q, k, v, z = l.c4(x)
                    if correct:
                        z = z + diff(k, v, q, l.gamma.to(v.dtype), self.mode)
            x = l.add(x, z)
        return F.linear(self.norm(x), self.emb.weight)


def log(**kw):
    with outfile.open('a') as f:
        f.write(json.dumps(kw, separators=(',', ':'), allow_nan=False) + '\n')
    print(
        kw['tag'],
        kw.get('arm', ''),
        kw.get('seed', ''),
        kw.get('loss', ''),
        kw.get('seconds', ''),
        flush=True,
    )


def run(arm, seed):
    status = check(7900)
    t.cuda.reset_peak_memory_stats()
    t.manual_seed(seed)
    with t.device('cuda'):
        net = PCAR(640, 25).setup(arm)
    opt = t.optim.AdamW(
        net.parameters(), lr=0.00045, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    starts = np.random.default_rng(seed).integers(0, len(train) - 512, 1800)
    xs = ReplayWindows(train, starts[:, None])
    buf = xs[0]

    def loss(x, off=0, cut=False):
        with t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
            y = net(x[:, :-1], off, cut)
            return (
                F.cross_entropy(y.flatten(0, 1), x[:, 1:].reshape(-1), reduction='none')
                .view(len(x), -1)
                .mean(1)
            )

    def back():
        net.zero_grad(set_to_none=True)
        a = loss(buf).mean()
        a.backward()
        return a

    @t.no_grad()
    def assess(n, off=0, cut=False):
        batch = 1 if n == 4096 else 8
        v = t.cat([loss(b, off, cut) for b in tests[n].split(batch)])
        return v.view(len(P['test']), -1).mean(1).cpu().tolist()

    g, j = capture_backward(back, 0.02)
    live = net.state_dict()
    vals = t.empty((1800, 2), device='cuda')
    tot = 0
    clock = None
    detail = {}
    idx = 0
    hist = []
    while idx < P['updates'] or tot <= P['cap']:
        until = idx + 4
        st = sync()
        for i in range(idx, until):
            buf.copy_(xs[i])
            g.replay()
            norm = t.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            vals[i, 0].copy_(j.detach())
            vals[i, 1].copy_(norm)
            opt.param_groups[0]['lr'] = 0.00045 * min(1.0, (i + 1) / 64)
            opt.step()
        tot += sync() - st
        idx = until
        if idx % 32 == 0:
            hist.append([idx, round(tot, 4), check(4100)])
        if tot <= P['cap']:
            clock = snapshot(live.values(), clock)
            when = idx
            period = tot
        if idx == P['updates']:
            detail['fixed'] = {
                'steps': idx,
                'secs': tot,
                'y': assess(512),
                'short': assess(128),
                'long': assess(4096),
                'offset': assess(512, 257),
                'cut': assess(512, 0, True),
            }
    assert clock is not None
    net.load_state_dict(dict(zip(live, clock)))
    detail['time'] = {'steps': when, 'secs': period, 'y': assess(512), 'cut': assess(512, 0, True)}
    a = vals[:idx].cpu().numpy()
    assert np.isfinite(a).all()
    log(
        tag='run',
        arm=arm,
        seed=seed,
        loss=round(float(np.mean(detail['fixed']['y'])), 6),
        seconds=round(tot, 3),
        data=detail,
        room=status,
        hist=hist,
        peak=t.cuda.max_memory_allocated(),
        params=sum(p.numel() for p in net.parameters()),
        grad=float(a[:, 1].max()),
        clips=int((a[:, 1] > 2).sum()),
        starts=hashlib.sha256(starts.tobytes()).hexdigest(),
    )


def get(i):
    p = inputs / f'book{i}.bin'
    b = p.read_bytes() if p.exists() else data(i)
    hashes[i] = hashlib.sha256(b).hexdigest()
    return body_tensor(b)


if __name__ == '__main__':
    t.set_num_threads(1)
    check(8200)
    t.cuda.set_per_process_memory_fraction(0.38)
    t.cuda.set_stream(t.cuda.Stream())
    P = dict(
        train=[1661, 2701, 1342],
        test=[125, 1952, 203, 236, 4300, 1268],
        updates=160,
        cap=4.8,
        seeds=[16301, 16307, 16319, 16333],
        arms=[
            '0/center',
            '0/none',
            '0/energy',
            '0/v15',
            '.01/v15',
            '.04/v15',
            '0/short',
            '0/sum',
            '0/diff',
            '0/free',
        ],
    )
    outfile = Path('lm16.jsonl')
    hist = list(map(json.loads, outfile.read_text().splitlines())) if outfile.exists() else []
    hashes = {}
    train = t.cat([get(i) for i in P['train']])
    books = [get(i) for i in P['test']]
    tests = {
        n: t.cat(
            [
                b[
                    t.linspace(0, len(b) - n - 1, 1 if n == 4096 else 4, device='cuda').long()[
                        :, None
                    ]
                    + t.arange(n + 1, device='cuda')
                ]
                for b in books
            ]
        )
        for n in (128, 512, 4096)
    }
    sig = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if hist:
        assert hist[0]['source'] == sig and hist[0]['plan'] == P
    else:
        log(
            tag='setup',
            plan=P,
            hashes=hashes,
            torch=t.__version__,
            gpu=t.cuda.get_device_name(),
            source=sig,
        )
    done = {(a['seed'], a['arm']) for a in hist if a['tag'] == 'run'}
    for r, s in enumerate(P['seeds']):
        order = np.random.default_rng(P['seeds'][r - r % 2]).permutation(P['arms']).tolist()
        for m in order[:: 1 - 2 * (r % 2)]:
            if (s, m) in done:
                continue
            run(m, s)
            gc.collect()
            t.cuda.empty_cache()
    log(tag='end')
