"""Time final-query training from cached projections and frozen hidden states."""

from pathlib import Path
import json, os, sys, time, hashlib, math, gc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch as t
import torch.nn.functional as F
from torch import nn
import numpy as np
import fit15 as f
from pcar_common.runtime import capture_backward, snapshot
import relation15 as op
import joint14
from kernel import make, gain
from extract import sync, room, sha


class Head(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.new = mode in ('v15', 'energy', 'linear', 'permuted', 'v15ce', 'free')
        self.old = mode in ('v14', 'v14sq')
        if self.old or self.new:
            self.r = nn.Parameter(
                t.zeros(7168 if mode == 'free' else 3584 if self.new else 56, device='cuda')
            )
        self.a = nn.Parameter(t.zeros(168, device='cuda'))
        self.s = nn.Parameter(
            0.03 * t.randn(4, 128, 7, device='cuda'),
            requires_grad=self.new or self.old or mode in ('cross', 'square'),
        )
        self.c = nn.Parameter(t.tensor(-2.12, device='cuda'))
        self.b = nn.Parameter(t.tensor(0.0, device='cuda'))

    def forward(self, b, capture=False, sign=1):
        if self.new:
            H, X, D = op.prepare(f.inputs(b), f.omega[b], self.s, self.mode)
        elif self.old:
            H, X, D = joint14.all_features(
                f.inputs(b), f.omega[b], self.s, 'pair' if self.mode == 'v14' else 'sham'
            )
        else:
            H, X = make(
                f.inputs(b), f.omega[b], self.s, 'v' if self.mode in ('baseV', 'vCE') else self.mode
            )
        y = H.flatten(1) + gain(X, 0.5 * self.a.tanh())
        if self.old and sign:
            y = y + sign * joint14.read(D, 0.5 * self.r.tanh())
        z = f.gap(b, y)
        delta = t.zeros_like(z)
        if self.new:
            delta = (D * self.r.tanh()).sum(-1) * (1.0 / 3584**0.5)
        if capture:
            return t.stack((z, delta), -1)
        return z * self.c.exp() + self.b + sign * delta

    def clear(self, seed):
        t.manual_seed(seed)
        with t.no_grad():
            if self.new or self.old:
                self.r.zero_()
            self.a.zero_()
            self.s.normal_(0, 0.03)
            self.c.fill_(-2.12)
            self.b.zero_()


class Trainer:
    def __init__(self, mode):
        self.m = Head(mode)
        self.idx = f.fit[: P['batch']].clone()
        self.pars = [v for v in self.m.parameters() if v.requires_grad]

        def step():
            self.m.zero_grad(set_to_none=True)
            loss = op.objective(self.m(self.idx), f.Y[self.idx], mode in ('vCE', 'v15ce'))
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.pars, 1.0)
            return loss

        self.graph, self.loss = capture_backward(step)

    def fit(self, seed, lr):
        self.m.clear(seed)
        opt = t.optim.AdamW(self.pars, lr=lr, weight_decay=0.01, fused=True)
        rng = np.random.default_rng(seed + 1337)
        order = t.as_tensor(
            np.concatenate(
                [
                    (2 * rng.permutation(f.nb // 2)[:, None] + np.arange(2)).ravel()
                    for j in range(100)
                ]
            ),
            device='cuda',
        ).reshape(-1, P['batch'])
        elapsed = 0.0
        timed = step = buffer = None
        live = self.m.state_dict()
        self.graph.replay()
        opt.step()
        self.m.clear(seed)
        for u in opt.state.values():
            for v in u.values():
                v.zero_()
        for j in range(0, len(order), 2):
            start = sync()
            for b in (order[j], order[j + 1]):
                self.idx.copy_(b)
                self.graph.replay()
                opt.step()
            elapsed += sync() - start
            if j + 2 == P['steps']:
                step = (dict(zip(live, snapshot(live.values()))), j + 2, elapsed)
            if elapsed <= P['cap']:
                buffer = snapshot(live.values(), buffer)
                timed = (dict(zip(live, buffer)), j + 2, elapsed)
            if elapsed > P['cap'] and step:
                break
        assert step and timed and elapsed > P['cap'] and t.isfinite(self.loss.detach())
        return dict(fixed=step, time=timed)

    @t.no_grad()
    def eval_one(self, state, pilot):
        weights, n, sec = state
        m = self.m
        m.load_state_dict(weights)

        def score(idx, sign=1):
            return t.cat([m(b, True, sign) for b in idx.split(96)])

        rz = score(f.dev)
        dev = float(
            F.binary_cross_entropy_with_logits(rz[:, 0] * m.c.exp() + m.b + rz[:, 1], f.Y[f.dev])
        )
        out = dict(steps=n, sec=sec, c=float(m.c.exp()), b=float(m.b), dev=dev)
        if not pilot:
            z = score(f.test)
            out.update(
                dev_raw=f.arr(rz[:, 0]),
                dev_shift=f.arr(rz[:, 1]),
                raw=f.arr(z[:, 0]),
                npar=sum(p.numel() for p in self.pars),
            )
            if m.new:
                out.update(delta=f.arr(z[:, 1]), rms=float(m.r.square().mean().sqrt()))
            if m.mode == 'v14':
                out.update(cut=f.arr(score(f.test, 0)[:, 0]))
        return out


if __name__ == '__main__':
    P = json.loads(Path('plan715.json').read_text())
    f.output = Path(sys.argv[2])
    if f.output.exists():
        raise FileExistsError
    f.setup(Path(sys.argv[1]))
    sync()
    st = t.cuda.Stream()
    t.cuda.set_stream(st)
    f.log(
        tag='plan',
        plan=P,
        device=t.cuda.get_device_name(),
        torch=t.__version__,
        data=sha(Path('groups12.json').read_bytes()),
        rows=f.enc(json.dumps([[a, g, y, len(ids)] for a, g, y, ids in f.rows]).encode()),
        full=f.arr(f.data['full'][f.test]),
        source={
            name: sha(Path(name).read_bytes())
            for name in [
                'fit15.py',
                'kernel.py',
                'joint14.py',
                'paths.py',
                'clock15.py',
                'relation15.py',
                'extract.py',
                'plan715.json',
            ]
        },
    )
    models = {m: Trainer(m) for m in P['modes']}
    choice = {}
    for j, l in enumerate(P['lr']):
        for name in P['modes'] if not j else P['modes'][::-1]:
            room(2700)
            model = models[name]
            res = model.fit(P['pilot'], l)
            for k, v in res.items():
                dev = model.eval_one(v, True)
                key = name + '_' + k
                choice[key] = min(choice.get(key, (1.0e9, 0.0)), (dev['dev'], l))
                f.log(tag='pilot', mode=name, budget=k, lr=l, **dev)
    f.log(tag='lock', choice=choice)
    for j, seed in enumerate(P['seeds']):
        ix = (j // 2) % 6
        order = P['modes'][ix:] + P['modes'][:ix]
        for name in order if j % 2 == 0 else order[::-1]:
            model = models[name]
            opts = {k: choice[name + '_' + k][1] for k in ('fixed', 'time')}
            for lr in sorted(set(opts.values())):
                gpu = room(2700)
                res = model.fit(seed, lr)
                for k, x in opts.items():
                    if lr == x:
                        data = model.eval_one(res[k], False)
                        if seed == P['seeds'][0] and k == 'fixed':
                            data['params'] = {a: f.arr(v, '<f4') for a, v in res[k][0].items()}
                        f.log(tag='eval', mode=name, budget=k, lr=lr, seed=seed, room=gpu, **data)
    f.log(tag='end', peak=t.cuda.max_memory_allocated())
