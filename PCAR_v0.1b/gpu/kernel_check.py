"""Compare fused CUDA outputs and gradients with PyTorch."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

from pathlib import Path
import sys, json, hashlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fused15 import Fused, Model, t, F, Op
from select15 import correction
from train import room


def check(T, kind):
    b = 2
    d = 192
    x = t.randn(b, T, d * 3, device='cuda', dtype=t.bfloat16, requires_grad=True)
    w = t.randn(4, 3, 1, 64, device='cuda', requires_grad=True)
    g = t.randn(3, 1, 64, device='cuda', requires_grad=True)
    par = [x, w, g] if kind else [x, w]
    y = Op.apply(x, w, g, kind)
    q, k, v = x.view(b, T, 3, d // 64, 64).permute(2, 0, 3, 1, 4).unbind(0)
    h = F.pad(k * v, (0, 0, 3, 0))
    ref = q * sum(h[:, :, 3 - j : 3 - j + T] * w[j].bfloat16() for j in range(4))
    if kind and T >= 3:
        with t.autocast('cuda', dtype=t.bfloat16, enabled=kind >= 4):
            ref = (
                ref
                + correction(
                    k,
                    v,
                    g.bfloat16(),
                    ('none', 'pair', 'square', 'fast', 'pair', 'square')[kind],
                    True,
                )
            ).bfloat16()
    elif kind:
        ref = ref + 0 * g.bfloat16()
    ref = ref.transpose(1, 2).reshape_as(y)
    diff = float((y.float() - ref.float()).abs().max())
    dy = t.randn_like(y)
    v0 = t.autograd.grad(y, par, dy)
    v1 = t.autograd.grad(ref, par, dy)
    rel = [
        float((a.float() - b.float()).norm() / b.float().norm().clamp_min(0.001))
        for a, b in zip(v0, v1)
    ]
    assert diff == 0 and max(rel) < 0.03, (diff, rel)
    return [T, kind, diff, rel]


@t.no_grad()
def full(mode):
    t.manual_seed(15277)
    with t.device('cuda'):
        a = Fused(128, 13).configure(mode)
    b = Model(128, 13).prepare(mode).to('cuda')
    b.load_state_dict({k: v for k, v in a.state_dict().items() if k != 'zero_gain'})
    xs = t.randint(0, 256, (2, 384), device='cuda')
    with t.autocast('cuda', dtype=t.bfloat16):
        obs = a(xs, mode)
        ref = b(xs, mode)
        xs[:, 150:] = 123
        prefix = a(xs, mode)
    e = float((obs - ref).abs().max())
    drift = float((obs[:, :150] - prefix[:, :150]).abs().max())
    assert e < 0.001 and drift == 0, (mode, e, drift)
    return [mode, e, drift]


if __name__ == '__main__':
    t.manual_seed(15691)
    t.set_num_threads(1)
    r = dict(
        gpu=t.cuda.get_device_name(),
        telemetry=room(),
        version=t.__version__,
        source={
            k: hashlib.sha256(Path(k).read_bytes()).hexdigest()
            for k in ('fused15.py', 'fused15.cu', 'kernel_check.py', 'select15.py')
        },
    )
    r['operators'] = [check(n, k) for n in [1, 3, 4, 17, 137, 512] for k in range(6)]
    print('operator', len(r['operators']), flush=True)
    r['models'] = [full(m) for m in ['short', 'c4/none', 'c4/pair', 'c4/square', 'c4/fast']]
    with open('kernel_check.json', 'x') as f:
        json.dump(r, f, separators=(',', ':'))
    print('ok', r['models'])
