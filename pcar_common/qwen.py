"""Shared last-query attention, relation features and A/B readout operations.

The archived Qwen projection has four groups, seven heads per group and width
128. The skew feature operator also supports user-supplied group/head sizes.
All operations preserve the order of the archived FP32/BF16 calculations.
"""
import math

import torch as t
import torch.nn.functional as F


def gather(x, i):
    # For contiguous frozen CPU inputs the same index applies to the whole
    # channel row. Keep the original autograd scatter for repeated indices.
    if (x.device.type == 'cpu' and i.device == x.device and x.is_contiguous()
            and i.dtype == t.long and i.size(0) == x.size(0) and i.numel() >= 16
            and not (x.requires_grad and t.is_grad_enabled())):
        n, h, length, d = x.shape
        # Out-of-range positions must never cross into a neighboring head.
        lo, hi = t.aminmax(i)
        if lo.item() < 0 or hi.item() >= length:
            raise IndexError('Position outside token axis')
        offsets = t.arange(n * h, device=x.device).view(n, h, 1) * length
        rows = (offsets + i[:, None, :]).flatten()
        return x.view(n * h * length, d).index_select(0, rows).view(n, h, i.size(1), d)
    return x.gather(2, i[:, None, :, None].expand(-1, x.size(1), -1, x.size(3)))


def _inv_rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1.e-8).rsqrt()


def std(x):
    return x * _inv_rms(x)


def _mask_stats(valid, dtype):
    weights = valid.to(dtype)
    return ~valid, weights / weights.sum(-1, keepdim=True).clamp_min(1)


def _standardize(s, invalid, weights):
    x = s.masked_fill(invalid, 0.)
    d = x - (x * weights).sum(-1, keepdim=True)
    return (d * ((d.square() * weights).sum(-1, keepdim=True) + 1.e-4).rsqrt()).clamp(-4, 4)


def zscore(s, valid):
    return _standardize(s, *_mask_stats(valid, t.float32))


def stdscore(z, mask):
    """The streaming API uses the score dtype even under outer autocast."""
    return _standardize(z, *_mask_stats(mask, z.dtype))


def _energy(q, k):
    return q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))


def attention(q, k, v, ell, positions):
    """Shared Qwen dense, local and two-slot attention with optional position buffer."""
    n, _, length, _ = v.shape
    V, K = v.float(), k.float()
    Q = q.float().reshape(n, 4, 7, 128)
    active = positions[None, :length] <= ell[:, None]
    e = _energy(Q, K).masked_fill(~active[:, None, None, :], -t.inf)
    dense = e.softmax(-1) @ V
    begin = 32 * (ell // 32)
    js = begin[:, None] + positions[None, :32]
    valid = js <= ell[:, None]
    loc = js.clamp_max(length - 1)
    local = e.gather(3, loc[:, None, None].expand(n, 4, 7, -1))
    L = local.masked_fill(~valid[:, None, None], -t.inf).softmax(-1)
    alpha = ((begin > 0).float() / (2 + ell - begin))[:, None, None, None]
    prior = (begin[:, None] + positions[:2] - 2).clamp_min(0)
    R = e.gather(3, prior[:, None, None].expand(n, 4, 7, -1)).softmax(-1) @ gather(V, prior)
    raw = L @ gather(V, loc)
    return (dense, raw, alpha, R, loc, L, e, V, K), Q, valid


def base(q, k, v, ell):
    return attention(q, k, v, ell, t.arange(v.size(2), device=q.device))[0]


def _fixed_parts(V, alpha, R, loc, L):
    z = F.pad(V, (0, 0, 2, 0))
    a, b = gather(z, loc + 1), gather(z, loc)
    A = (1 - alpha) * (L @ a) + alpha * R
    C = (1 - alpha) * (L @ (a * b))
    return A, C, z


def fixed(ell, V, alpha, R, loc, L):
    A, C, z = _fixed_parts(V, alpha, R, loc, L)
    direct = gather(z, ell[:, None] + 1) * (1 + gather(z, ell[:, None]))
    return A, C, direct


def _pack(*parts):
    return t.stack(parts, 1).flatten(2, 3).bfloat16()


def _v_basis(H, W, alpha, R, loc, L, V):
    A, C, _ = _fixed_parts(V, alpha, R, loc, L)
    return _pack((1 - alpha) * W + alpha * R - H, A + C - H, C)


def fixed_paths(x, mode):
    """Compute both frozen feature sets with one shared attention pass during setup."""
    H, W, alpha, R, loc, L, _, V, _ = base(*x)
    if mode in ('v', 'both'):
        v = _v_basis(H, W, alpha, R, loc, L, V)
        if mode == 'v':
            return H, v
    if mode not in ('ha', 'both'):
        raise ValueError(mode)
    ha = _pack((1 - alpha) * W + alpha * R - H, W - H, alpha * (R - H))
    return (H, v, ha) if mode == 'both' else (H, ha)


def gain(X, a):
    """One gain per 64-coordinate half head for input [N,3,28,128]."""
    return (X.float().unflatten(-1, (2, 64)) * a.view(1, 3, 28, 2, 1)).sum(1).flatten(1)


def roles(e, K, V, ell, omega, s):
    """Disjoint bit partitions for the signed v0.1b readout and v0.1c control."""
    index = t.arange(V.size(2), device=V.device)
    active = (index[None, :] < ell[:, None])[:, None, None]
    bit = t.arange(7, device=V.device) % 4
    left = (((index[None, :] >> bit[:, None]) & 1) == 0)[None, None]
    prior = 2. * omega[:, None, None, :].clamp_min(.001).log()
    stats = _mask_stats(active, t.float32)
    z = _standardize(e, *stats)
    P = (z + prior).masked_fill(~(left & active), -t.inf).softmax(-1)
    Q = (z.roll(1, 2) + prior).masked_fill(~((~left) & active), -t.inf).softmax(-1)
    x = _standardize((std(K) @ s).transpose(-1, -2), *stats).tanh()

    def center(p, a):
        return .5 * p * (a - (a * p).sum(-1, keepdim=True))

    return P, Q, center(P, x), center(Q, x.roll(1, 2))


def _normalize(a):
    return a * (a.square().sum(-1, keepdim=True) + .0001).rsqrt()


def features(e, K, V, ell, omega, s, mode, diagnostics=False):
    P, Q, f, g = roles(e, K, V, ell, omega, s)
    # Reuse frozen values. Retain the two original gradient paths when fitting V.
    values = std(V)
    u = _normalize(f) @ values
    if V.requires_grad and t.is_grad_enabled():
        values = std(V)
    v = (_normalize(g) @ values).roll(53 if mode == 'permuted' else 1, -1)
    if diagnostics:
        return P, Q, f, g, u, v
    if mode == 'linear':
        return ((u + v) * .70710678).flatten(1)
    a, b = (u + v).square(), (u - v).square()
    if mode == 'free':
        return .25 * t.cat([a.flatten(1), b.flatten(1)], -1)
    return (.25 * (a + b if mode == 'energy' else a - b)).flatten(1)


def prepare(x, omega, s, mode):
    H, W, alpha, R, loc, L, e, V, K = base(*x)
    X = _v_basis(H, W, alpha, R, loc, L, V)
    return H, X, features(e, K, V, x[-1], omega, s, mode)


def last_query_features(q, k, v, end, rarity, steer, mode, *, training_head=False):
    """Compute only the relation branch. The strict prefix mask also excludes padding."""
    G, D, H = steer.shape
    query = q.float().reshape(q.size(0), G, H, D)
    K = k.float()
    e = _energy(query, K)
    if mode == 'v15':
        return features(e, K, v.float(), end, rarity, steer, mode)
    mask = (t.arange(k.size(2), device=k.device)[None, :] < end[:, None])[:, None, None, :]
    stats = _mask_stats(mask, t.float32 if training_head else e.dtype)
    logits = _standardize(e, *stats) + 2. * rarity[:, None, None, :].clamp_min(.001).log()
    p = logits.masked_fill(stats[0], -t.inf).softmax(-1)
    # The public module cast K twice. Reuse the cast for inference but retain
    # both rounding paths for gradients into BF16 or FP64 source tensors.
    if not training_head and k.requires_grad and t.is_grad_enabled():
        K = k.float()
    # Normalize in the owned FP32 cast only if autograd cannot need its
    # unmodified contents. Neither the caller's input nor a view is mutated.
    if k.dtype != t.float32 and not (t.is_grad_enabled() and (q.requires_grad or k.requires_grad)):
        K.mul_(_inv_rms(K))
    else:
        K = std(K)
    x = _standardize((K @ steer).transpose(-1, -2), *stats).tanh()
    del K
    f = p * (x - (x * p).sum(-1, keepdim=True))
    if v.dtype != t.float32 and not (t.is_grad_enabled() and v.requires_grad):
        V = v.float()
        V.mul_(_inv_rms(V))
    else:
        V = std(v.float())
    u = _normalize(f) @ V
    v = u.roll(1, 2)
    shift = 53 if mode == 'shift' else 1
    a, c = u.roll(shift, -1), v.roll(shift, -1)
    if mode == 'square':
        y = (u.square() + c.square() - v.square() - a.square()) * .35355339059
    elif mode == 'diff':
        y = (u.square() - c.square() - v.square() + a.square()) * .35355339059
    elif mode == 'linear':
        y = (u + c - v - a) * .5
    elif mode == 'sym':
        y = (u * c + v * a) * .70710678
    else:
        y = (u * c - v * a) * .70710678
    return y.flatten(1)
