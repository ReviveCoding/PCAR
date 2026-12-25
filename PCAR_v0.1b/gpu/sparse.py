"""Compressed 25-layer model with V and HA2 baselines."""

import torch as t
import torch.nn.functional as F

if __package__:
    from .train import LM, op
else:
    from train import LM, op
from pcar_common.backbone import combine_history, fixed_values, history_mask, local_attention


def parse(mode):
    a, b = mode.split(':')
    return a, float(b)


def transform(q, k, v, kind):
    if kind == 'identity':
        return q, k, v
    if kind == 'cross':
        return q, k, fixed_values(v)[0]
    z = F.pad(v, (0, 0, 2, 0))
    a, b = z[:, :, 1:-1], z[:, :, :-2]
    if kind == 'delay':
        return q, k, a
    if kind == 'b2':
        return q, k, t.addcmul(a, b, b)
    if kind == 'a2':
        return q, k, t.addcmul(a, a, a)
    if kind == 'ab':
        return q, k, t.lerp(a, b, 0.5)
    if kind in ('polar', 'sq'):
        p = (a + b).square()
        m = (a - b).square()
        return q, k, a + 0.25 * (p - m if kind == 'polar' else p + m)
    w = t.addcmul(a, a, b)
    if kind == 'key':
        k = t.addcmul(k, k, a)
    if kind == 'query':
        q = t.addcmul(q, q, a)
    if kind == 'key2':
        k = t.addcmul(k, a, b)
    if kind == 'query2':
        q = t.addcmul(q, a, b)
    if kind == 'gate':
        w = t.addcmul(a, a, k)
    if kind == 'assist':
        w = t.addcmul(w, k, a)
    if kind == 'queryV':
        w = t.addcmul(a, a, q)
    if kind == 'sum':
        w = t.addcmul(a, b, v)
    if kind == 'last':
        w = t.addcmul(a, a, v)
    if kind == 'long':
        w = t.addcmul(a, a, F.pad(v[:, :, :-3], (0, 0, 3, 0)))
    if kind == 'amp':
        w = t.addcmul(a, a, b, value=2.0)
    if kind == 'half':
        w = t.addcmul(a, a, b, value=0.5)
    return q, k, w


class Model(LM):
    def compress(self):
        for i, layer in enumerate(self.layers):
            if i == len(self.layers) // 2:
                continue
            layer.qkv.weight = t.nn.Parameter(layer.qkv.weight[-self.d :].detach().clone())
            layer.qkv.out_features = self.d
        return self

    def forward(self, ids, mode='p112b_skey', return_route=None):
        if ':' not in mode:
            return super().forward(ids, mode)
        form, r = parse(mode)
        core = form.startswith('core_')
        if core:
            form = form[5:]
        n = ids.shape[1]
        B = self.B
        if n % B:
            ids = F.pad(ids, (0, (-n) % B))
        h = self.start(ids, 0)
        mask = history_mask(ids.shape[1], B, ids.device)
        for i, layer in enumerate(self.layers):
            if core and i != len(self.layers) // 2:
                nrm = layer.inorm(h)
                v = (
                    F.linear(nrm, layer.qkv.weight[-self.d :])
                    .view(*h.shape[:2], self.d // 64, 64)
                    .transpose(1, 2)
                )
                _, _, w = transform(None, None, v, form)
                h = layer.add(h, w)
                continue
            q, k, v = layer.heads(h)
            q, u, w = transform(q, k, v, form)
            y = local_attention(q, u, w, B)
            glob = i == len(self.layers) // 2
            kk, vv = layer.pack(*[z.unflatten(-2, (-1, B)) for z in (k, v, y)], 'skey')
            if q.shape[2] > B:
                weights = layer.near.repeat(1, 1, q.shape[2] // B - 1, 1).to(y.dtype)
                y = combine_history(q, y, kk, vv, B, glob, mask, weights)
            if return_route is not None:
                return_route.append((q, u, w, y))
            if r:
                y = t.lerp(y, w, r)
            h = layer.add(h, y)
        return F.linear(self.norm(h[:, :n]), self.emb.weight)
