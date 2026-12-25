"""One final-query conditional pair per head. Input projections inherited from Qwen."""

import torch as t

if __package__:
    from .paths import jointmap, weighted
else:
    from paths import jointmap, weighted
from pcar_common.qwen import base, fixed, fixed_paths, gain, gather, std, zscore


def gather_pos(v, loc):
    return gather(v, loc)


def weights(e, K, V, eos, omega, steer, style='cross'):
    mask = t.arange(V.size(2), device=V.device)[None, :] < eos[:, None]
    active = mask[:, None, None]
    r = omega[:, None, None, :]
    if style == 'plain':
        r = t.ones_like(r)
    z = zscore(e, active)
    # opposite saliences produce distinct roles. Centered query-key term remains head-specific.
    delta = (std(K) @ steer).transpose(-1, -2)
    u = zscore(delta, active)
    if style == 'prior':
        u = t.zeros_like(u)
    logits = t.stack([z + 0.65 * u, z.roll(1, 2) - 0.65 * u], 2) + 2.0 * r.clamp_min(
        0.001
    ).log().unsqueeze(2)
    return logits.masked_fill(~active.unsqueeze(2), -t.inf).softmax(-1).unbind(2)


def rel(p, q, V, omega, eos, style):
    valid = t.arange(V.size(2), device=V.device)[None, :] < eos[:, None]
    r = valid.float() * omega
    r = r / r.sum(-1, keepdim=True).clamp_min(1.0e-7)
    X = V - r[:, None, None] @ V
    # Conditional roles excluding the diagonal. Square and product share the same moments.
    if style == 'fast':
        u = p * q
        d = (1 - u.sum(-1, keepdim=True)).clamp_min(1.0e-7)
        P = p @ X
        return ((P - u @ X) + (P * (q @ X) - u @ X.square())) / d
    a, b, c, sq, _, _ = weighted(p, q, X)
    return a + {'add': b, 'square': sq, 'only': a * 0.0, 'cut': a * 0.0}.get(style, c)


def make(x, omega, steer, mode='all', rho=0.75, capture=False):
    if mode in ('v', 'ha'):
        return fixed_paths(x, mode)
    q, k, v, ell = x
    H, W, alpha, R, loc, L, e, V, K = base(q, k, v, ell)
    U = (1 - alpha) * W + alpha * R
    out = {}

    def emit(name, a, b, c):
        out[name] = t.stack([a, b, c], 1).flatten(2, 3).bfloat16()

    if mode == 'all':
        emit('ha', U - H, W - H, alpha * (R - H))
    A, C, J = fixed(ell, V, alpha, R, loc, L)
    F0 = A + C
    M = t.lerp(F0, J, rho)
    if mode == 'all':
        emit('v', U - H, F0 - H, C)
    if mode in ('all', 'bridge'):
        emit('bridge', U - H, F0 - H, M - H)
        if mode == 'bridge':
            return H, out['bridge']
    if mode != 'all':
        p, r = weights(e, K, V, ell, omega, steer, mode)
        emit(mode, U - H, M - H, rel(p, r, V, omega, ell, 'fast' if mode == 'cross' else mode))
        return H, out[mode]
    diag = {}
    for style in ('cross', 'plain', 'prior'):
        p, r = weights(e, K, V, ell, omega, steer, style)
        for m in ['cross', 'add', 'square', 'only'] if style == 'cross' else [style]:
            emit(m, U - H, M - H, rel(p, r, V, omega, ell, m))
        if capture:
            i, j = jointmap(p, r)
            diag[style] = (p, r, i, j)
    return H, out, diag


def projection(X, g):
    return (X.float() * g.view(-1, 1, 28, 128)).unflatten(-1, (2, 64)).sum(-1).flatten(1)
