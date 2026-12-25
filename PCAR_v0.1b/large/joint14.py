"""Compute the off-diagonal cross moment with fixed row and column sums.

Each head uses two disjoint sets of positions. The readout scales the
result after the moment calculation, leaving both marginals unchanged.
"""

import torch as t
from kernel import base, weights, fixed, rel, std


def parts(s, K):
    # Head j uses bit j of position, generating two disjoint groups over the full prefix.
    i = t.arange(K.size(2), device=K.device)
    b = t.arange(7, device=K.device)
    mask = ((i[None, :] >> b[:, None]) & 1).to(K.dtype)
    mask = t.stack((mask, 1 - mask), 0)[None, None]
    x = (3.0 * (std(K) @ s).transpose(-1, -2)).tanh()
    return mask, x, x.roll(1, 2)


def centered(p, x, mask):
    m = p.unsqueeze(2) * mask
    a = (m * x.unsqueeze(2)).sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp_min(1.0e-16)
    # Use 0 for empty or tiny sets to avoid unstable conditional expectations.
    return 0.5 * m * (x.unsqueeze(2) - a) * (m.sum(-1, keepdim=True) > 1.0e-16)


def factors(p, q, K, s):
    mask, x, y = parts(s, K)
    return centered(p, x, mask), centered(q, y, mask.flip(2))


def change(p, q, K, V, s, kind='pair'):
    f, g = factors(p, q, K, s)
    u = f @ V.unsqueeze(2)
    v = g @ V.unsqueeze(2)
    if kind == 'perm':
        v = v.roll(1, -1)
    a = (u + v).square()
    b = (u - v).square()
    d = (1 - (p * q).sum(-1, keepdim=True)).clamp_min(1.0e-7)
    return 0.25 * (a + b if kind == 'sham' else a - b).sum(2) / d


def all_features(x, omega, s, mode):
    Q, k, v, ell = x
    H, W, alpha, R, loc, L, e, V, K = base(*x)
    U = (1 - alpha) * W + alpha * R
    A, C, J = fixed(ell, V, alpha, R, loc, L)
    M = t.lerp(A + C, J, 0.75)
    p, q = weights(e, K, V, ell, omega, t.zeros_like(s))
    Z = rel(p, q, V, omega, ell, 'fast')
    X = t.stack([U - H, M - H, Z], 1).flatten(2, 3).bfloat16()
    if mode == 'null':
        return H, X, None
    D = change(p, q, K, V, s, mode)
    return H, X, 32.0 * D.flatten(1, 2)


def read(d, a):
    return (d.unflatten(-1, (2, 64)) * a.view(1, 28, 2, 1)).flatten(1)
