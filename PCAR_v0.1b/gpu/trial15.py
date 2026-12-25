"""Train the 25-layer byte models with CUDA graphs."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import os, sys, time, json, math, hashlib, gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch as t
import torch.nn.functional as F
from train import room, sync
from pcar_common.runtime import capture_backward, snapshot, ReplayWindows
from pcar_common.experiment import source_hashes
from pcar_common.books import body_tensor
from select15 import Model as ReferenceModel


def log(**r):
    with fn.open('a') as f:
        f.write(json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n')
    print(r['tag'], r.get('seed'), r.get('mode'), r.get('sec'), r.get('mean'), flush=True)


def book(i):
    from books import data

    b = data(i)
    log(tag='file', book=i, digest=hashlib.sha256(b).hexdigest())
    return body_tensor(b)


def windows(i):
    x = book(i)
    return x[
        t.linspace(0, len(x) - 513, P['windows'], device='cuda').long()[:, None]
        + t.arange(513, device='cuda')
    ]


def run(mode, seed, lr, pilot, target, cap):
    telemetry = room()
    t.cuda.reset_peak_memory_stats()
    t.manual_seed(seed)
    is_v14 = mode in ('pair', 'sham')
    use_kernel = fused and not is_v14
    if use_kernel:
        from fused15 import Fused
    with t.device('cuda'):
        net = (Fused if use_kernel else ReferenceModel)(640, 25)
    if use_kernel:
        net.configure(mode)
    else:
        net.prepare(mode)
    at_mac = 0
    if fused:
        mac = (
            252 * 640 + 256 + 33
            if is_v14
            else 300 * 640 + 256 + 6 * (513 if mode == 'short' else 129)
        ) * 640
        at_mac = P['matrix_budget'] // mac
    opt = t.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    starts = np.random.default_rng(seed).integers(0, len(train) - 512, size=2600)
    xs = ReplayWindows(train, starts[:, None])
    buf = xs[0]

    def losses(x, k=''):
        with t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
            h = net(x[:, :-1], k or mode)
            return F.cross_entropy(h.flatten(0, 1), x[:, 1:].reshape(-1), reduction='none').view(
                len(x), 512
            )

    def backward():
        net.zero_grad(set_to_none=True)
        y = losses(buf).mean()
        y.backward()
        return y

    @t.no_grad()
    def assess(k=''):
        test = books
        y = t.cat([losses(x, k).mean(1) for x in test.split(6)]).view(-1, P['windows'])
        return y.cpu().double().numpy().round(7).tolist()

    g, loss = capture_backward(backward)
    hist = []
    stages = {}
    total = 0.0
    last = 0
    sd = None
    # AdamW updates these tensors in place. Traverse the module only once.
    live = net.state_dict()
    logs = t.empty(2600, 2, device='cuda')
    while last < max(target, at_mac) or (cap and total <= cap):
        n = 16 if not cap or total < cap - 1.2 or total > cap else 4
        hi = min(last + n, min(k for k in (160, 384, target, 2600, at_mac) if last < k))
        assert hi > last
        a = sync()
        for i in range(last, hi):
            buf.copy_(xs[i])
            g.replay()
            norm = t.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            logs[i, 0].copy_(loss.detach())
            logs[i, 1].copy_(norm)
            opt.param_groups[0]['lr'] = lr * min(1.0, (i + 1) / 64.0)
            opt.step()
        total += sync() - a
        hist.append([hi, total])
        last = hi
        if hi < target and hi in (160, 384):
            stages[str(hi)] = dict(step=hi, sec=total, scores=assess())
        if hi == target:
            stages['fixed'] = dict(step=hi, sec=total, scores=assess())
        if hi == at_mac:
            stages['mac'] = dict(
                step=hi,
                sec=total,
                scores=stages['fixed']['scores'] if hi == target else assess(),
                mac_per_token=mac,
            )
        if cap and total <= cap:
            sd = snapshot(live.values(), sd)
            ticket = (hi, total)
        if hi % 96 == 0:
            room()
    x = logs[:last].cpu().numpy()
    assert np.isfinite(x).all() and x[:, 0].max() < 50
    if cap:
        assert sd is not None
        net.load_state_dict(dict(zip(live, sd)))
        stages['time'] = dict(step=ticket[0], sec=ticket[1], scores=assess())
        if mode == 'c4/pair':
            arch = mode.split('/')[0] + '/'
            if fused:
                stages['time'].update(
                    cut=assess(arch + 'none'),
                    square=assess(arch + 'square'),
                    fast=assess(arch + 'fast'),
                )
            else:
                stages['time'].update(
                    cut=assess(arch + 'none'),
                    reverse=assess(arch + 'invert'),
                    square=assess(arch + 'square'),
                    fast=assess(arch + 'fast'),
                )
                trace = []
                with t.no_grad(), t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
                    net(books[:4, :-1], mode, trace)
                stages['time']['drms'] = t.stack(trace).tolist()

        if mode in ('prefix', 'binprefix'):
            stages['time'].update(
                cut=assess('cover' if mode == 'prefix' else 'bins'),
                reverse=assess('invert' if mode == 'prefix' else 'bininvert'),
            )
            trace = []
            with t.no_grad(), t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
                net(books[:4, :-1], mode, trace)
            d, q = trace[0]
            stages['time']['coupling'] = [
                float(d.float().square().mean().sqrt()),
                float(q[:, :, 4:].float().tanh().abs().mean()),
            ]
    mean = float(np.mean(stages['fixed']['scores']))
    log(
        tag='pilot' if pilot else 'run',
        mode=mode,
        seed=seed,
        lr=lr,
        sec=total,
        stages=stages,
        hist=hist,
        mean=mean,
        curve=x[::16].round(5).tolist(),
        room=telemetry,
        params=sum(p.numel() for p in net.parameters()),
        active=sum(p.numel() for p in net.parameters() if p.grad is not None),
        grad=float(x[:, 1].max()),
        clips=int((x[:, 1] > 2).sum()),
        peak=t.cuda.max_memory_allocated(),
        offset=hashlib.sha256(starts.tobytes()).hexdigest(),
    )
    return mean


def trial(*args):
    v = run(*args)
    gc.collect()
    t.cuda.empty_cache()
    return v


def main(use_fused=False):
    global fused, P, fn, train, books
    fused = use_fused
    P = json.loads(Path(sys.argv[2]).read_text())
    fn = Path(sys.argv[1])
    if ('matrix_budget' in P) != fused:
        raise ValueError('Wrong training plan')
    seen = set()
    if fn.exists():
        rows = [json.loads(x) for x in fn.read_text().splitlines()]
        assert rows[0]['plan'] == P and rows[-1]['tag'] != 'end'
        if rows[0].get('common') != source_hashes():
            raise ValueError('Changed common sources')
        for k, h in rows[0]['sha'].items():
            assert hashlib.sha256(Path(k).read_bytes()).hexdigest() == h
        seen = {(e['seed'], e['mode']) for e in rows if e['tag'] == 'run'}
    t.set_num_threads(1)
    room()
    t.cuda.set_per_process_memory_fraction(0.42)
    stream = t.cuda.Stream()
    t.cuda.set_stream(stream)
    files = [
        'train.py',
        'sparse.py',
        'mixer14.py',
        'trial15.py',
        'select15.py',
        'extended.py',
        'bins14.py',
        sys.argv[2],
        'books.py',
    ]
    if fused:
        files.extend(['fuse_train.py', 'fused15.cu', 'fused15.py'])
    log(
        tag='meta',
        plan=P,
        gpu=t.cuda.get_device_name(),
        torch=t.__version__,
        common=source_hashes(),
        sha={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},
    )
    train = t.cat([book(i) for i in P['train']])
    books = t.cat([windows(i) for i in P['test']])
    for j, s in enumerate(P['seeds']):
        seq = np.random.default_rng(P['seeds'][j - j % 2]).permutation(P['arms']).tolist()
        for m in seq if j % 2 == 0 else seq[::-1]:
            if (s, m) in seen:
                continue
            trial(m, s, P.get('rates', {}).get(m, P['lr']), False, P['steps'], P['cap'])
    log(tag='end', room=room())


if __name__ == '__main__':
    main()
