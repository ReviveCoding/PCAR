"""PCAR v12. Last query. Distinct conditional roles over the entire visible prefix."""

import torch as t
from torch import nn
import torch.nn.functional as F
from pcar_common.qwen import attention, gather, std


def weighted(p, q, v, stats=False):
    # p,q = [batch, GQA group, local bridge, history]
    u = p * q
    a, b = p @ v, q @ v
    m = u @ v
    mm = u @ v.square()
    d = (1 - u.sum(-1, keepdim=True)).clamp_min(1.0e-7)
    A = (a - m) / d
    B = (b - m) / d
    cross = (a * b - mm) / d
    aa = (p @ v.square() - mm) / d
    bb = (q @ v.square() - mm) / d
    return A, B, cross, 0.5 * (aa + bb), 0.5 * (aa - bb), d


def jointmap(p, q):
    # Exact joint MAP without constructing an outer product.
    x, i = p.topk(2, -1)
    y, j = q.topk(2, -1)
    eq = i[..., 0] == j[..., 0]
    second = x[..., 1] * y[..., 0] > x[..., 0] * y[..., 1]
    return t.where(eq & second, i[..., 1], i[..., 0]), t.where(eq & ~second, j[..., 1], j[..., 0])


# A common computational graph is used for trained controls. The last coordinate freezes routing.
FLAGS = {
    'cross': [1, 0, 0, 0, 0, 0],
    'square': [0, 1, 0, 0, 0, 0],
    'diff': [0, 0, 1, 0, 0, 0],
    'add': [0, 0, 0, 1, 0, 0],
    'static': [1, 0, 0, 0, 0, 1],
    'raw': [0, 0, 0, 0, 1, 1],
}


class Path(nn.Module):
    def __init__(self, mode, device='cpu', prior=2.0):
        super().__init__()
        self.register_buffer('flags', t.tensor(FLAGS[mode], device=device, dtype=t.float32))
        self.register_buffer('r', t.arange(130, device=device))
        self.bias = nn.Parameter(t.zeros(4, 2, 130, device=device))
        self.direction = nn.Parameter(0.003 * t.randn(4, 256, 2, device=device))
        self.sim = nn.Parameter(t.zeros(4, 2, 2, device=device))
        self.gate = nn.Parameter(t.zeros(28, 4, 8, device=device))
        self.logtemp = nn.Parameter(t.tensor(-2.45, device=device))
        with t.no_grad():
            self.bias[:, 0, 1] = prior
            self.bias[:, 1, 2] = prior
            self.sim[:, :, 0] = 0.12
            self.sim[:, :, 1] = 0.08
            self.gate[:, 0] = 0.03
            self.gate[:, 2] = 0.03

    def forward(self, q, k, v, ell, inter=None, stats=False):
        n, H, T, D = v.shape
        assert T <= 128 and H == 4 and D == 128
        parts, Q, valid = attention(q, k, v, ell, self.r)
        dense, raw, alpha, R, loc, L, energy, V, K = parts
        if getattr(self, 'fast', False):
            U = (1 - alpha) * raw + alpha * R
            alt = t.stack([U - dense, raw - dense, alpha * (R - dense), raw], -2)
            w = 0.8 * self.gate.tanh().reshape(1, 4, 7, 4, 8, 1)
            return (dense + (alt.unflatten(-1, (8, 16)) * w).sum(-3).flatten(-2)).flatten(1)
        # Zero padding supplies missing predecessors at the start of the sequence.
        kp = F.pad(std(K), (0, 0, 2, 0))
        vp = F.pad(V, (0, 0, 2, 0))
        hist = self.r[None, None, : T + 2] - 2
        lag = loc[:, :, None] - hist
        legal = (lag >= 1) & ((hist >= 0) | (lag <= 2))
        li = lag.clamp(0, 129)
        relative = self.bias[:, :, li].permute(2, 0, 1, 3, 4)
        features = t.cat([kp, std(vp)], -1)
        token = (features @ self.direction).transpose(-1, -2).unsqueeze(-2)
        context = (std(Q.mean(2)).unsqueeze(-2) @ kp.transpose(-1, -2)) / 128**0.5
        link = (gather(kp, loc + 2) @ kp.transpose(-1, -2)) / 128**0.5
        sim = self.sim[None, :, :, :, None]
        logits = (
            relative
            + token
            + sim[:, :, :, 0:1] * context.unsqueeze(2)
            + sim[:, :, :, 1:2] * link.unsqueeze(2)
        )
        s = logits.clamp(-7, 7).masked_fill(~legal[:, None, None], -t.inf).softmax(-1)
        old = (lag[:, None, None] == self.r[1:3][None, None, :, None, None]).float()
        flags = self.flags
        p, q = t.lerp(s, old, flags[5]).unbind(2)
        if inter == 'anchor':
            p, q = old.expand(-1, 4, -1, -1, -1).unbind(2)
        if inter == 'flat':
            p = q = legal[:, None].float().expand(-1, 4, -1, -1) / legal.sum(-1)[:, None, :, None]
        if inter in ('hard', 'ids') or stats:
            i, j = jointmap(p, q)
        if inter == 'ids':
            return (
                loc[:, None] + 2 - i,
                loc[:, None] + 2 - j,
                (valid & (loc >= 2))[:, None].expand_as(i),
            )
        if inter == 'hard':
            p = t.zeros_like(p).scatter_(-1, i[..., None], 1.0)
            q = t.zeros_like(q).scatter_(-1, j[..., None], 1.0)
        if inter == 'reverse':
            p, q = q, p
        a, b, c, sq, diff, d = weighted(p, q, vp)
        factor = (
            flags[0] * c
            + flags[1] * sq
            + flags[2] * diff
            + flags[3] * (a + b) * 0.5
            + flags[4] * gather(V, loc)
        )
        if inter == 'square':
            factor = sq
        if inter == 'cut':
            factor = factor * 0
        if inter == 'roll':
            factor = factor.roll(1, -1)
        local = 1 - alpha
        A = local * (L @ a) + alpha * R
        B = local * (L @ b)
        C = local * (L @ factor)
        U = local * raw + alpha * R
        # Raw dual-path HA2 control may optimize local and prior contributions separately.
        basis = t.stack([A - dense, B, C, U - dense], -2)
        alt = t.stack([U - dense, raw - dense, alpha * (R - dense), raw], -2)
        basis = t.lerp(basis, alt, flags[4])
        w = 0.8 * self.gate.tanh().reshape(1, 4, 7, 4, 8, 1)
        out = dense + (basis.unflatten(-1, (8, 16)) * w).sum(-3).flatten(-2)
        if inter == 'native':
            out = dense
        if inter == 'v10':
            out = A + C
        if inter == 'ha2':
            out = U
        if stats:
            x = loc[:, None] + 2
            assert (i != j).all() and (i < x).all() and (j < x).all()
            mask = (valid & (loc >= 2))[:, None].expand_as(i)

            def avg(x):
                return (x.float() * mask).sum() / mask.sum()

            h1, h2 = x - i, x - j
            stats = t.stack(
                [
                    avg((h1 == 1) & (h2 == 2)),
                    avg(h1 > 4),
                    avg(h2 > 4),
                    avg(h1),
                    avg(h2),
                    avg((p.max(-1).values * q.max(-1).values).clamp_max(1)),
                    avg(d[..., 0]),
                ]
            )
            return out.flatten(1), stats
        return out.flatten(1)
