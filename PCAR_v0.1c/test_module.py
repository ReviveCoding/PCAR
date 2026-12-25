from pcar import *
import ast, sys, os, json
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, 'gpu')
from lm16 import diff
from kernel import base, std, zscore
import relation15

node = next(
    n
    for n in ast.parse(Path('gpu/head16.py').read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name == 'pair'
)
exec(compile(ast.Module(body=[node], type_ignores=[]), 'head16.py', 'exec'), globals())
t.manual_seed(17303)
t.set_num_threads(1)
res = {}
for mode in ('center', 'energy', 'diff', 'sum', 'v15'):
    net = C4Residual(3, 16, mode=mode)
    q, k, v = [t.randn(2, 3, 27, 16) for i in range(3)]
    ref = diff(k, v, q, net.gamma, mode)
    a = net(q, k, v)
    state = None
    out = []
    for r in [slice(0, 1), slice(1, 3), slice(3, 5), slice(5, 21), slice(21, 27)]:
        z, state = net(q[:, :, r], k[:, :, r], v[:, :, r], state, True)
        out.append(z)
    t.testing.assert_close(a, ref)
    t.testing.assert_close(t.cat(out, 2), ref)
    res[mode + '_chunk'] = float((t.cat(out, 2) - ref).abs().max().detach())
q = t.randn(4, 28, 128)
k, v = [t.randn(4, 4, 65, 128) for i in range(2)]
data = {'ell': t.tensor([19, 32, 60, 64])}
prior = t.rand(4, 65)
inputs = lambda b: [q[b], k[b], v[b], data['ell'][b]]
b = t.arange(4)
for mode in ['skew', 'square', 'diff', 'linear', 'shift', 'sym']:
    net = LastQueryResidual(mode=mode)
    r = pair(b, net.s, mode)
    p = net.features(q, k, v, data['ell'], prior)
    t.testing.assert_close(p, r)
    res[mode + '_last'] = float((p - r).abs().max().detach())
    net.r.data.normal_()
    x = t.randn(4)
    assert ((net(q, k, v, data['ell'], prior, x, 'gain') + x).sign() == x.sign()).all()
    net(q, k, v, data['ell'], prior, x, 'mixed').sum().backward()
    assert t.isfinite(net.s.grad).all()
z = t.randn(2, 16, 2)
d = t.randn_like(z)
y = (z > 0).float()
l = paired_objective(z, d, y)
c = lambda x: F.binary_cross_entropy_with_logits(x, y, reduction='none')
t.testing.assert_close(
    l,
    c(z + d).mean()
    + 0.3 * d.mean(2).square().mean()
    + 0.6 * (c(z + d) - c(z)).reshape(2, -1).mean(1).amax().relu(),
)
print('PASS', res)
