"""Prefix moments and a short-convolution mixer for the byte model."""

if __package__:
    from . import bins14
    from .mixer14 import t, F, Baseline, Net, transform, adjust, context
else:
    import bins14
    from mixer14 import t, F, Baseline, Net, transform, adjust, context


def prefix(q, k, v, sham=False):
    """Complementary supports per head, every prefix, uniform token marginals.
    The current row is excluded. Evaluate sum (V_i-mu_V) tanh(k_i) / 2
    in each group, then combine. Each channel has its own distribution.
    """
    T = v.size(2)
    i = t.arange(T, device=q.device)
    h = t.arange(v.size(1), device=q.device) % 7
    m = ((i[None, :] >> h[:, None]) & 1)[None, :, :, None].to(k.dtype)
    x = k.float().tanh()
    v = v.float()

    def stats(z):
        return F.pad(z[:, :, :-1].float().cumsum(2), (0, 0, 1, 0))

    def half(m):
        w = stats(m)
        a = stats(x * m)
        b = stats(v * m)
        c = stats((x * v) * m)
        return 0.5 * (c - a * b / w.clamp_min(1)) * (w > 1)

    u = half(m)
    r = half(1 - m)
    plus = (u + r).square()
    minus = (u - r).square()
    den = (i * (i - 1)).clamp_min(1)[None, None, :, None]
    return (0.5 * (plus + minus if sham else plus - minus) / den) * q.float().tanh()


class Extended(Net):
    extra_modes = ('bins', 'prefix', 'marginal', 'invert', 'binprefix', 'bininvert')
    prefix = staticmethod(prefix)
    binned = staticmethod(bins14.prefix)

    def short(self, ids):
        x = self.start(ids, 0)
        for i, l in enumerate(self.layers):
            if (i + 1) % 4:
                z = l.c4(x)[-1]
            else:
                z = F.scaled_dot_product_attention(*l.heads(x), is_causal=True)
            x = l.add(x, z)
        return F.linear(self.norm(x), self.emb.weight)

    def forward(self, ids, mode='pair', trace=None):
        if mode == 'short':
            return self.short(ids)
        return super().forward(ids, mode, trace)
