"""Residuals for the C4 mixer and the final Qwen query."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import math
import torch as t
from torch import nn
import torch.nn.functional as F
from pcar_common.backbone import c4_residual
from pcar_common.qwen import last_query_features, std as _rms, stdscore as _stdscore


class C4Residual(nn.Module):
    """Q,K,V [batch, heads, tokens, channels]. Insert after the C4 mixer, before O.
    For streaming, keep the returned state independently for each layer and sequence.
    Contiguous unpadded streams only. Reset at document boundaries.
    """

    def __init__(self, heads, channels, init=1.0, mode='center'):
        super().__init__()
        self.gamma = nn.Parameter(t.full((heads, 1, channels), float(init)))
        if mode not in ('center', 'energy', 'diff', 'v15', 'sum'):
            raise ValueError(mode)
        self.mode = mode

    def forward(self, q, k, v, state=None, return_state=False):
        if q.ndim != 4 or not (q.shape == k.shape == v.shape) or q.size(2) == 0:
            raise ValueError('Expected nonempty Q,K,V of the same four-dimensional shape')
        n = q.size(2)
        if state is not None:
            if any(a.size(2) > 3 for a in state):
                raise ValueError('At most three history steps')
            k = t.cat([state[0], k], 2)
            v = t.cat([state[1], v], 2)
        skip = min(n, max(0, 3 - (k.size(2) - n)))
        out = q * 0 if skip == n else c4_residual(q, k, v, self.gamma.to(v.dtype), self.mode, skip)
        if not return_state:
            return out
        return out, (k[:, :, -3:].clone(), v[:, :, -3:].clone())


class LastQueryResidual(nn.Module):
    """Q [B,G*H,D], rotary K and V [B,G,T,D] as used in Qwen (V is not rotated).
    end [B] is the index of the final prompt token, excluded from candidate roles.
    Rarity [B,T] is 1 minus training document frequency. No labels or groups at inference.
    The module outputs an additive residual for a binary logit difference.
    """

    def __init__(self, groups=4, heads=7, width=128, mode='skew'):
        super().__init__()
        if min(width, heads) < 2:
            raise ValueError(
                'Each group requires at least two heads and each head at least two channels'
            )
        self.s = nn.Parameter(t.empty(groups, width, heads).normal_(0, 0.03))
        self.r = nn.Parameter(t.zeros(groups * heads * width))
        if mode not in ('skew', 'square', 'diff', 'linear', 'sym', 'shift'):
            raise ValueError(mode)
        self.mode = mode

    def features(self, q, k, v, end, rarity):
        return last_query_features(q, k, v, end, rarity.float(), self.s.float(), self.mode)

    def forward(self, q, k, v, end, rarity, common=None, variant='direct'):
        h = self.features(q, k, v, end, rarity) * self.r.float().tanh()
        s = math.sqrt(self.r.numel())
        if variant == 'direct':
            return h.sum(-1) / s
        if common is None:
            raise ValueError('Pass the common margin for gain or mixed')
        if variant == 'gain':
            return common * t.expm1(0.5 * (h.sum(-1) / s).tanh())
        if variant == 'mixed':
            if self.r.numel() % 2:
                raise ValueError('Mixed readout requires even total width')
            a, g = h.reshape(len(h), -1, 2).sum(1).unbind(-1)
            return (a + common.tanh() * g) / s
        raise ValueError(variant)


def paired_objective(z0, d, y, guard=None):
    """Inputs [task,question,2] in AB,BA order. Optionally use a disjoint guard triple."""

    def ce(z, target):
        return F.binary_cross_entropy_with_logits(z, target, reduction='none')

    fit = ce(z0.detach() + d, y)
    a, r, tgt = guard if guard is not None else (z0, d, y)
    excess = ce(a.detach() + r, tgt) - ce(a.detach(), tgt)
    return fit.mean() + 0.3 * d.mean(-1).square().mean() + 0.6 * excess.mean((1, 2)).amax().relu()
