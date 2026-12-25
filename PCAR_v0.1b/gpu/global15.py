"""Four query-conditioned history distributions with constant-size sufficient statistics.
Each completed B-token block contributes every position to exactly one of four banks.
"""

import torch as t
import torch.nn.functional as F

if __package__:
    from .bins14 import features, group
    from .select15 import Model, correction
else:
    from bins14 import features, group
    from select15 import Model, correction
from pcar_common.backbone import local_attention, partial_attention


def slots(q, k, v, B=32, R=8, temp=2.0):
    T = v.size(-2)
    assert T > B and T % B == 0 and B % 4 == 0

    def unpack(x):
        return x[..., :-B, :].unflatten(-2, (-1, B // 4, 4)).transpose(-3, -2)

    # (batch,head,block,role,positions,dim)
    K, V = unpack(k), unpack(v)
    Q = q[..., B:, :].unflatten(-2, (-1, B)).unsqueeze(-3)
    a, b = features(Q, K, R, temp, sharp=(temp == 6.0))
    x = (a.transpose(-1, -2) @ V).cumsum(-4)
    y = a.sum(-2).cumsum(-3)
    return (b @ (x / y.unsqueeze(-1))).unbind(-3)


def read(q, k, v, arm='pair', B=32, R=8, temp=2.0):
    if v.shape[-2] <= B:
        return t.zeros_like(v)
    fp = t.float64 if q.dtype == t.float64 else t.float32
    with t.autocast(q.device.type, enabled=False):
        a, b, c, d = slots(q.to(fp), k.to(fp), v.to(fp), B, R, temp)
        avg = (a + b + c + d) * 0.25
        if arm == 'none':
            z = avg
        else:
            u = a - c
            w = b - d
            gate = q[..., B:, :].to(fp).unflatten(-2, (-1, B)).tanh()
            p = (u + w).square()
            n = (u - w).square()
            r = gate * (p + n if arm == 'square' else p - n) / 16.0
            z = avg - r if arm == 'invert' else avg + r
        return F.pad(z.flatten(-3, -2).to(v.dtype), (0, 0, B, 0))


class Memory(Model):
    """Explicit extended-context variant. Local path uses C4. Query mixing at layer 12."""

    def prepare(self, mode):
        return super().prepare('c4/pair')

    def forward(self, ids, mode='mem/pair', trace=None):
        if not mode.startswith('mem/'):
            return super().forward(ids, mode, trace)
        arm = mode.split('/')[-1]
        n = ids.size(1)
        B = 128
        compact = (
            self.compact_tail and not self.training and not t.is_grad_enabled() and trace is None
        )
        alignment = 32 if compact else B
        if n % alignment:
            ids = F.pad(ids, (0, (-n) % alignment))
        x = self.start(ids, 0)
        for i, l in enumerate(self.layers):
            if (i + 1) % 4 == 0:
                q, k, v = l.heads(x)
                z = partial_attention(q, k, v, B)
                if i == 11 and arm != 'off':
                    y = read(q, k, v, arm, temp=6.0 if arm == 'sharp' else 2.0)
                    if trace is not None:
                        trace.append(y.float().square().mean().sqrt().detach())
                    z = z + 0.25 * y
            else:
                z = (
                    l.relation(x, 'pair')
                    if i % 4 == 1 and trace is None and l._fused_relation
                    else None
                )
                if z is None:
                    q, k, v, z = l.c4(x)
                    if i % 4 == 1:
                        z = z + correction(k, v, l.gamma.to(v.dtype), 'pair', True)
            x = l.add(x, z)
        return F.linear(self.norm(x[:, :n]), self.emb.weight)
