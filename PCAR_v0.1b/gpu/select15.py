"""Causal fixed-width attention and a zero-marginal four-cell term."""

if __package__:
    from .extended import Extended, t, F
else:
    from extended import Extended, t, F
from pcar_common.backbone import fixed_values, local_attention, partial_attention


def diff(k, v, close):
    if close:
        return k[:, :, 3:] - k[:, :, 1:-2], v[:, :, 2:-1] - v[:, :, :-3]
    return k[:, :, 3:] - k[:, :, 2:-1], v[:, :, 1:-2] - v[:, :, :-3]


def correction(k, v, g, mode, close):
    u, r = diff(k, v, close)
    if mode == 'fast':
        val = (u * r) * (0.25 * g)
    else:
        a = (u + r).square()
        b = (u - r).square()
        val = (a + b if mode == 'square' else a - b) * (
            g * (-0.0625 if mode == 'invert' else 0.0625)
        )
    return F.pad(val, (0, 0, 3, 0))


class Model(Extended):
    def prepare(self, mode):
        if mode == 'short':
            return self.hybrid()
        if '/' not in mode:
            if mode not in ('raw_skey', 'dense_skey', 'p112b_skey'):
                self.compress()
            return self
        arch, arm = mode.split('/')
        if arch == 'c4':
            return self.prepare_c4(arm != 'none')
        if arch in ('conv', 'c2', 'c1', 'c3'):
            self.hybrid()
        for i, l in enumerate(self.layers):
            if (i + 1) % 4:
                if arch in ('lean', 'lite'):
                    l.qkv.weight = t.nn.Parameter(l.qkv.weight[-self.d :].detach().clone())
                    l.qkv.out_features = self.d
                if arm != 'none' and self.active(i, arch):
                    l.gamma = t.nn.Parameter(
                        l.out.weight.new_full(
                            (l.H, 1, 64),
                            0.25
                            if arch == 'conv'
                            else (
                                1.0
                                if arch.startswith("c") or arch in ("rapid", "attn", "mix")
                                else 0.65
                            ),
                        )
                    )
        return self

    def active(self, i, arch):
        if arch in ('c2', 'mix', 'rapid', 'attn'):
            return i in (0, 4, 8, 12)
        if arch == 'c1':
            return i in (0, 4)
        return arch not in ('lite', 'few', 'c4') or i % 4 == 1

    def forward(self, ids, mode='conv/pair', trace=None):
        if '/' not in mode:
            return super().forward(ids, mode, trace)
        arch, arm = mode.split('/')
        n = ids.size(1)
        B = 128
        compact = (
            self.compact_tail
            and not self.training
            and not t.is_grad_enabled()
            and trace is None
            and arch == 'c4'
        )
        alignment = 8 if compact else B
        if n % alignment:
            ids = F.pad(ids, (0, (-n) % alignment))
        x = self.start(ids, 0)
        for i, l in enumerate(self.layers):
            if (
                arch == 'c4'
                and i % 4 == 1
                and arm != 'none'
                and trace is None
                and l._fused_relation
            ):
                fused = l.relation(x, arm)
                if fused is not None:
                    x = l.add(x, fused)
                    continue
            if (i + 1) % 4 == 0:
                q, k, v = l.heads(x)
                z = partial_attention(q, k, v, B)
            else:
                if arch in ('lean', 'lite'):
                    v = l.qkv(l.inorm(x)).view(*x.shape[:2], self.d // 64, 64).transpose(1, 2)
                    k = v
                    z = fixed_values(v)[0]
                elif arch in ('conv', 'c4', 'c2', 'c1', 'c3'):
                    q, k, v, z = l.c4(x)
                else:
                    q, k, v = l.heads(x)
                    if arch == 'rapid':
                        a = k * v
                        z = q * (a + F.pad(a[:, :, :-1], (0, 0, 1, 0)) * 0.8)
                    elif arch == 'mix':
                        a = k * v
                        z = q * F.pad(a[:, :, :-1], (0, 0, 1, 0))
                    elif arch == 'attn':
                        z = partial_attention(q, k, v, B)
                    elif arch in ('delay', 'few'):
                        z = t.addcmul(F.pad(v[:, :, :-1], (0, 0, 1, 0)), q, k)
                    elif arch == 'direct':
                        z = t.addcmul(v, q, F.pad(k[:, :, :-1], (0, 0, 1, 0)))
                    else:
                        raise ValueError(arch)
                if self.active(i, arch) and arm != 'none':
                    d = correction(k, v, l.gamma.to(v.dtype), arm, arch != 'conv')
                    if trace is not None:
                        trace.append(d.float().square().mean().sqrt().detach())
                    z = z + d
            x = l.add(x, z)
        return F.linear(self.norm(x[:, :n]), self.emb.weight)
