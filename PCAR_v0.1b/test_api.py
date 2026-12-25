import torch as t, json, sys
from pathlib import Path
from pcar import ByteLM, QwenMargin, history, op, local

t.manual_seed(1501)
t.set_num_threads(1)
modes = ['short', 'pair', 'c4/none', 'c4/pair', 'c4/square', 'mem/pair']
for mode in modes:
    model = ByteLM(64, 13, mode)
    x = t.randint(256, (1, 299))
    z = model(x)
    assert z.shape == (1, 299, 256)
    with t.no_grad():
        assert (z[:, :187] - model(x[:, :187])).abs().max() < 2e-5
    (z.square().mean()).backward()
    for n, v in model.named_parameters():
        if v.grad is not None:
            assert v.grad.isfinite().all()
        if n.endswith('gamma'):
            assert v.grad is not None and v.grad.norm() > 0
    with t.no_grad():
        if mode in ('mem/pair', 'c4/pair'):
            assert (z - model(x, 'none')).norm() > 0
    del model, x, z
print('causal training path ok')
# Dense causal reference for memory: compute exact history distributions including every past token.
for T, B, R in [(96, 32, 8), (104, 8, 4)]:
    q, k, v = xs = [t.randn(1, 2, T, 64, dtype=t.float64, requires_grad=True) for _ in range(3)]
    out = history(q, k, v, 'pair', B, R)
    rows = [t.zeros_like(q[:, :, :B])]
    for j in range(B, T, B):
        mu = []
        for m in range(4):
            K, V = k[:, :, m:j:4], v[:, :, m:j:4]
            Q = q[:, :, j : j + B]
            g = lambda x: x.unflatten(-1, (-1, R)).sum(-2) * (R / 64) ** 0.5
            a = (2 * g(K)).clamp(-12, 12).softmax(-2)
            b = (2 * g(Q)).softmax(-1)
            p = b @ a.transpose(-2, -1)
            assert float((p.sum(-1) - 1).abs().max().detach()) < 1e-12
            mu.append(p @ V)
        a, b, c, d = mu
        rows.append(0.25 * (a + b + c + d + Q.tanh() * (a - c) * (b - d)))
    dense = t.cat(rows, 2)
    assert (dense - out).abs().max() < 1e-10
    dr = t.randn_like(dense)
    for a, b in zip(t.autograd.grad(dense, xs, dr), t.autograd.grad(out, xs, dr)):
        assert (a - b).abs().max() < 1e-9
print('memory values & gradients ok')
q = t.randn(3, 28, 128)
k = t.randn(3, 4, 128, 128)
v = t.randn_like(k)
ell = t.tensor([39, 82, 103])
ids = t.randint(30000, (3, 128))
for name in ['v15', 'energy', 'linear', 'permuted', 'v15ce']:
    trained = '--cold' not in sys.argv
    model = QwenMargin(name, trained)
    if not trained:
        model.r.data.normal_()
    y, d = model(q, k, v, ell, ids)
    pad = t.arange(128) > ell[:, None]
    with t.no_grad():
        y2, d2 = model(
            q,
            k.masked_fill(pad[:, None, :, None], 10.0),
            v.masked_fill(pad[:, None, :, None], 12.0),
            ell,
            ids.masked_fill(pad, 123),
        )
    assert t.equal(y, y2) and t.equal(d, d2) and float(d.detach().norm()) > 0
    model.score(y.float().mean(1), d).sum().backward()
    assert model.s.grad.norm() > 0 and model.r.grad.norm() > 0
    if name == 'v15':
        from pcar import kernel

        E = kernel.base(q, k, v, ell)[-3]
        with t.no_grad():
            p, r, f, h = op.roles(E, k, v, ell, model.prior[ids], model.s)
        for sign in (1.0, -1.0):
            P = p.unsqueeze(-1) * r.unsqueeze(-2) + sign * f.unsqueeze(-1) * h.unsqueeze(-2)
            assert P.min() > -1e-7 and P.diagonal(dim1=-2, dim2=-1).abs().max() == 0
            assert (P.sum(-1) - p).abs().max() < 3e-7 and (P.sum(-2) - r).abs().max() < 3e-7
print('Qwen adapter, marginals, padding, gradient ok')
from pcar import BoundedQwenMargin

bounded = BoundedQwenMargin(trained='--cold' not in sys.argv)
yy, u = bounded(q, k, v, ell, ids)
assert yy.shape == (3, 3584) and u.shape == (3, 2)
if '--cold' not in sys.argv:
    assert u.norm() > 0 and bounded.b == 0
margins = t.linspace(-20.0, 20.0, 10001)
u = 8.0 * t.randn(10001, 2)
z = bounded.score(margins, u)
z0 = bounded.score(margins, u, 0)
ok = z0.abs() > 0.2 * t.exp(t.tensor(0.5))
assert ((z[ok] > 0) == (z0[ok] > 0)).all()
print('Bounded evidence checks ok')
