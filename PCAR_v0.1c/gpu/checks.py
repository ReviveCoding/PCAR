"""Test centering, causality and the explicit token-pair gradient on CPU."""

from pathlib import Path
import torch as t, ast, json, math, os

os.chdir(Path(__file__).resolve().parent)
t.set_num_threads(1)
from lm16 import PCAR, diff
from kernel import base, std, zscore
import relation15

# Importing head16 would load the model checkpoint. Only pair() is needed here.
node = next(
    n
    for n in ast.parse(Path('head16.py').read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name == 'pair'
)
exec(compile(ast.Module(body=[node], type_ignores=[]), 'head16.py', 'exec'), globals())
t.manual_seed(16841)
d = {}


def chk(name, e, tol=1e-10):
    n = float(e.detach().abs().max())
    d[name] = n
    assert n < tol, (name, n)


batch = 3
T = 38
q = t.randn(batch, 28, 128, dtype=t.double)
k, v = [t.randn(batch, 4, T, 128, dtype=t.double) for _ in range(2)]
# base() explicitly uses FP32. Match at that precision.
data = {'ell': t.tensor([11, 23, 37])}
prior = t.rand(batch, T)
s = t.randn(4, 128, 7, requires_grad=True)
inputs = lambda b: [q[b], k[b], v[b], data['ell'][b]]
b = t.arange(batch)
z = pair(b, s, 'skew')
out = base(*inputs(b))
e, V, K = out[-3:]
mask = (t.arange(T)[None, :] < data['ell'][:, None])[:, None, None, :]
p = (
    (zscore(e, mask) + 2 * prior[:, None, None, :].clamp_min(0.001).log())
    .masked_fill(~mask, -t.inf)
    .softmax(-1)
)
x = zscore((std(K) @ s).transpose(-1, -2), mask).tanh()
f = p * (x - (p * x).sum(-1, keepdim=True))
h = f / (f.square().sum(-1, keepdim=True) + 0.0001).sqrt()


def anti(h):
    m = h.unsqueeze(-1) * h.roll(1, 2).unsqueeze(-2)
    return m - m.transpose(-1, -2)


A = anti(h)
chk('margins', A.sum(-1), 4e-6)
chk('no_self', A.diagonal(dim1=-1, dim2=-2))
W = std(V)
u = (W[:, :, None] * (A @ W[:, :, None].roll(1, -1))).sum(-2) / math.sqrt(2)
chk('explicit_vs_fast', u.flatten(1) - z, 1e-5)
g = t.randn_like(z)
dx = t.autograd.grad((g * z).sum(), s, retain_graph=True)[0]
dy = t.autograd.grad((g * u.flatten(1)).sum(), s)[0]
chk('relative_grad', (dx - dy).norm() / dx.norm(), 1e-5)
p2 = p.roll(1, 2)
ref = 0.5 * (p.unsqueeze(-1) * p2.unsqueeze(-2) + p2.unsqueeze(-1) * p.unsqueeze(-2))
for sign in [-1, 1]:
    pr = ref + sign * anti(f) / 8
    assert pr.min() >= -1e-8
    chk('joint_' + str(sign), pr.sum(-1) - 0.5 * (p + p2), 1e-6)
K, V, Q = [t.randn(3, 4, T, 64, dtype=t.double) for _ in range(3)]
P = t.randn(4, 1, 64, dtype=t.double)
r = diff(K, V, Q, P, 'center')
chk(
    'common_shift',
    r - diff(K + t.randn_like(K[:, :, :1]), V + t.randn_like(V[:, :, :1]), Q, P, 'center'),
)
chk('early_zero', r[:, :, :3])
a = t.tensor([1.0, -1 / 3, -1 / 3, -1 / 3], dtype=t.double)
m = a[:, None] * a.roll(1)[None, :]
chk('center_row', m.sum(-1))
chk('center_column', m.sum(-2))
d['center_trace'] = m.trace().item()
assert abs(d['center_trace'] + 4 / 9) < 1e-10
v = t.randint(256, (2, 256))
v2 = v.clone()
v2[:, 125:] = (v2[:, 125:] + 7) % 256
with t.no_grad():
    for mode in ['0/center', '0/none', '0/energy', '0/diff', '0/v15', '0/sum', '0/free', '0/short']:
        net = PCAR(64, 6).setup(mode)
        scores = net(v)
        chk(mode + '_future', scores[:, :125] - net(v2)[:, :125], 1e-6)
        chk(mode + '_offset', scores - net(v, 257), 1e-6)
        if mode == '0/center':
            off = net(v, cut=True)
            for l in net.layers:
                if hasattr(l, 'gamma'):
                    l.gamma.zero_()
            chk('zero_cut', off - net(v))
print('PASS', len(d), 'checks')
