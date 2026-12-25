"""Causal v14 interactions on compressed v13 blocks."""

import torch as t
import torch.nn.functional as F

if __package__:
    from .sparse import Model as Baseline, transform
else:
    from sparse import Model as Baseline, transform
from pcar_common.backbone import history_mask, local_attention


def contrast(a, b, c, d, gate, sham=False):
    # Same two squares, signs chosen to compare dependence to additive per-role energy.
    u = a - c
    v = b - d
    z = (u + v).square()
    w = (u - v).square()
    return (z + w if sham else z - w) * (gate * (1.0 / 16))


def adjust(q, v, mode):
    z = F.pad(v, (0, 0, 4, 0))
    a, b, c, d = [z[:, :, j + 4 : j + v.shape[2]] for j in (3, 2, 1, 0)]
    l = q[:, :, 4:].tanh()
    if mode == 'reverse':
        l = -l
    if mode == 'static':
        l = l * 0 + 1
    return F.pad(contrast(a, b, c, d, l, mode == 'sham'), (0, 0, 4, 0))


def context(k, v, B):
    # Two taps in each completed block, coordinate-wise positive weights.
    K = k.unflatten(-2, (-1, B))[..., (B // 2 - 1) :: B // 2, :]
    V = v.unflatten(-2, (-1, B))[..., (B // 2 - 1) :: B // 2, :]
    H = K.float().sigmoid() + 0.0001
    A = (V.float() * H).sum(-2).cumsum(-2)
    R = A / H.sum(-2).cumsum(-2)
    return R[:, :, :-1].unsqueeze(-2).to(v.dtype)


class Net(Baseline):
    extra_modes = ()

    def forward(self, ids, mode='pair', trace=None):
        if mode in ('raw_skey', 'raw_merge', 'dense_skey', 'p112b_skey'):
            return super().forward(ids, mode)
        if mode == 'legacy':
            return super().forward(ids, 'core_cross:0.75')
        if (
            mode
            not in ('cover', 'pair', 'sham', 'reverse', 'static', 'delay', 'slot')
            + self.extra_modes
        ):
            raise ValueError(mode)
        n = ids.shape[1]
        B = self.B
        if n % B:
            ids = F.pad(ids, (0, (-n) % B))
        h = self.start(ids, 0)
        form = 'delay' if mode == 'delay' else 'cross'
        for i, layer in enumerate(self.layers):
            if i != len(self.layers) // 2:
                v = (
                    F.linear(layer.inorm(h), layer.qkv.weight[-self.d :])
                    .view(*h.shape[:2], self.d // 64, 64)
                    .transpose(1, 2)
                )
                h = layer.add(h, transform(None, None, v, form)[2])
                continue
            q, k, v = layer.heads(h)
            w = transform(q, k, v, form)[2]
            if mode in ('pair', 'sham', 'reverse', 'static'):
                delta = adjust(q, v, mode)
                if trace is not None:
                    trace.append((delta.detach(), q.detach()))
                w = w + delta.to(w.dtype)
            if mode in ('prefix', 'marginal', 'invert', 'binprefix', 'bininvert'):
                delta = self.prefix(q, k, v, mode == 'marginal')
                if mode in ('invert', 'bininvert'):
                    delta = -delta
                if trace is not None:
                    trace.append((delta.detach(), q.detach()))
                w = w + (8 * delta).to(w.dtype)
            y = local_attention(q, k, w, B)
            if q.shape[2] > B:
                if mode == 'slot':
                    mask = history_mask(q.shape[2], B, q.device)
                    r = F.scaled_dot_product_attention(
                        q[:, :, B:],
                        k[:, :, B // 2 - 1 :: B // 2],
                        v[:, :, B // 2 - 1 :: B // 2],
                        attn_mask=mask,
                    ).unflatten(-2, (-1, B))
                elif mode in ('bins', 'binprefix', 'bininvert'):
                    with t.autocast(q.device.type, enabled=False):
                        r = self.binned(q, k, v, B, 8)
                else:
                    r = context(k, v, B)
                z = t.lerp(
                    y[:, :, B:].unflatten(-2, (-1, B)), r, layer.near.to(y.dtype).unsqueeze(2)
                )
                y = t.cat((y[:, :, :B], z.flatten(-3, -2)), 2)
            h = layer.add(h, t.lerp(y, w, 0.75))
        return F.linear(self.norm(h[:, :n]), self.emb.weight)
