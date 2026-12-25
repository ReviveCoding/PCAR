"""Fixed number of key-weighted summaries, combined by a query-dependent mixture."""

import math
import torch as t


def group(x, R):
    d = x.size(-1)
    assert 0 < R <= d and d % R == 0
    return x.unflatten(-1, (d // R, R)).sum(-2) * math.sqrt(R / d)


def features(Q, K, R, temp=2.0, flat=False, sharp=False):
    alpha = (
        (group(K, R) * 6.0).clamp(-24.0, 24.0) if sharp else (group(K, R) * temp).clamp(-12.0, 12.0)
    ).exp()
    beta = (group(Q, R) * temp).softmax(-1)
    if flat:
        beta = beta * 0 + 1.0 / R
    return alpha, beta


def one_block(Q, K, V, mode):
    """K,V already selected from completed blocks. Query rows in a single block."""
    rank = int(mode[4])
    temp = 2.0
    a, b = features(Q, K, rank, temp, mode.endswith('flat'), mode.startswith(('bins4h', 'bins8h')))
    g = (a.transpose(-1, -2) @ V) / a.sum(-2).unsqueeze(-1)
    return b @ g


def prefix(q, k, v, B, R, temp=2.0, sharp=False):
    """[batch,heads,length,width] -> [batch,heads,blocks-1,B,width].
    The readout skips the first block.
    """
    assert B % 2 == 0 and q.size(-2) % B == 0 and q.size(-2) > B
    typ = v.dtype
    ft = t.float64 if typ == t.float64 else t.float32

    def slots(z):
        return z.unflatten(-2, (-1, B))[..., :-1, B // 2 - 1 :: B // 2, :].to(ft)

    Q = q[..., B:, :].unflatten(-2, (-1, B)).to(ft)
    K, V = slots(k), slots(v)
    a, b = features(Q, K, R, temp, False, sharp)
    U = (a.transpose(-1, -2) @ V).cumsum(-3)
    Z = a.sum(-2).cumsum(-2)
    return (b @ (U / Z.unsqueeze(-1))).to(typ)
