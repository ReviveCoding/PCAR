"""Local and cross-block attention schedules for the byte model."""

import torch as t
import torch.nn.functional as F
from pcar_common.backbone import (
    HybridBackbone,
    HybridBlock,
    combine_history,
    fixed_values,
    history_mask,
    local_attention,
)
from pcar_common.runtime import sync, wait_for_gpu


def plan(name, i, n):
    kind, bank = name.split('_')
    use = {
        'all': True,
        'odd': i % 2 == 0,
        'even': i % 2 == 1,
        'first': i == 0,
        'mid': i == n // 2,
        'early': i < 2,
        'end': i >= n - 2,
        'late': i >= 2,
        'top': i == n - 1,
        'lower': i < n // 2,
        'outer': i != n // 2,
    }
    digit = kind[-1]
    part = kind[:-1]
    if kind == 'stagger':
        return ('p112b' if i % 2 == 0 else 'p11kb'), bank
    if kind == 'twoline':
        return 'twoline', bank
    if kind == 'braid':
        return (['v', 'k', 'v', 'v', 'v'][i % 5]), bank
    if kind.startswith('test'):
        return (kind[4:] if i == n // 2 else 'v'), bank
    if kind.startswith('mix'):
        return (kind[3:] if i % 2 == 1 else 'v'), bank
    if kind.startswith('multi'):
        return kind[5:], bank
    if kind == 'kv':
        return kind, bank
    if kind.startswith('p'):
        return kind, bank
    if part == 'zip':
        return ('v' if i % 2 == 0 else 'k'), bank
    if part == 'pair':
        return ('v' if i == 0 else 'k' if i == 1 else 'n'), bank
    if kind in ('raw', 'old', 'local', 'dense'):
        return 'n', bank
    return (digit if use[part] else 'n'), bank


def delay(x, r=1):
    return F.pad(x[:, :, :-r], (0, 0, r, 0))


def transform(p, base, tag):
    a, b, c, code = tag[1:]
    g = {'s': 0.25, 'm': 0.5, 'b': 1.0, 'w': 2.0, 'n': -0.5, 'h': 0.75, 'e': 1.5}[code]
    return t.addcmul(p[a], p[b], p[c], value=g)


def op(k, v, tag):
    if tag == 'p112b':
        return k, fixed_values(v)[0]
    if tag == 'twoline':
        u = F.pad(v, (0, 0, 2, 0))
        return k, t.lerp(u[:, :, 1:-1], u[:, :, :-2], 0.5)
    if tag == 'p11rb':
        a = delay(v)
        a[:, :, ::32] = 0
        return k, t.addcmul(a, a, k)
    if tag == 'p11zb':
        return k, delay(t.addcmul(v, v, k))
    if tag == 'p11ab':
        a = delay(v)
        return k, t.addcmul(t.addcmul(a, a, a, value=0.5), k, k, value=0.5)
    if tag == 'p11fb':
        a = delay(v)
        return k, t.addcmul(a, a, k.roll(1, -1))
    if tag == 'p11db':
        a = delay(v)
        return k, t.addcmul(a, a, k * t.sign(a * k))
    if tag.startswith('p'):
        u = F.pad(v, (0, 0, 2, 0))
        p = {'0': v, '1': u[:, :, 1:-1], '2': u[:, :, :-2], 'k': k}
        if '3' in tag:
            p['3'] = delay(v, 3)
        return k, transform(p, v, tag)
    if tag == 'n':
        return k, v
    if tag == 'k':
        return delay(k), v
    if tag == 'v':
        return k, delay(v)
    if tag == 's':
        return delay(k), delay(v)
    if tag == 'b':
        return k, delay(v, 2)
    if tag == 'r':
        return delay(k, 2), v
    if tag == 'd':
        return k, v - delay(v)
    if tag == 'a':
        return k, (v + delay(v)) * 0.5
    if tag == 'g':
        return k, t.lerp(v, delay(v), 0.75)
    if tag == 'm':
        return t.lerp(k, delay(k), 0.5), v
    if tag == 'x':
        return k, t.cat((v[:, :, :, :32], delay(v[:, :, :, 32:])), dim=-1)
    a = delay(v)
    if tag == 'key':
        return k, t.addcmul(a, a, k, value=0.5)
    if tag == 'keylow':
        return k, t.addcmul(a, a, k, value=0.2)
    if tag == 'pay':
        return k, t.addcmul(a, a, v, value=0.5)
    if tag == 'paylow':
        return k, t.addcmul(a, a, v, value=0.2)
    if tag == 'prev':
        return k, t.addcmul(a, a, a, value=0.5)
    if tag == 'aux':
        return t.addcmul(k, k, a, value=0.5), a
    if tag == 'cur':
        return k, t.addcmul(v, a, k, value=0.5)
    if tag == 'plain':
        return k, t.lerp(a, v, 0.1)
    if tag == 'reverse':
        return k, t.lerp(a, v, -0.25)
    if tag == 'wide':
        return k, t.lerp(a, delay(v, 2), 0.25)
    if tag == 'bridge':
        return t.addcmul(k, a, v, value=0.5), a
    if tag == 'acc':
        return k, t.lerp(v, a, k.sigmoid())
    if tag == 'uk':
        return t.lerp(k, delay(k), 0.25), a
    if tag == 'ind':
        return t.lerp(k, delay(k), -0.25), a
    if tag == 'ngram':
        return k, t.addcmul(a, a, delay(v, 2), value=0.5)
    if tag == 'avg':
        return k, t.lerp(v, delay(v, 2), 0.5)
    if tag == 'horizon':
        return k, t.cat((a[..., :32], delay(v, 2)[..., 32:]), -1)
    if tag == 'ripple':
        return k, t.addcmul(a, v, k, value=0.5)
    if tag == 'triple':
        return k, t.addcmul(a, v, delay(v, 2), value=0.5)
    raise ValueError(tag)


class Block(HybridBlock):
    def pack(self, k, v, h, bank):
        a, b = v[..., -2:-1, :], v[..., -1:, :]
        l, r = k[..., -2:-1, :], k[..., -1:, :]
        c = h[..., -1:, :]
        if bank == 'ckey':
            l = c
        elif bank == 'vkey':
            l = b
        elif bank == 'flip':
            l, r = r, l
        elif bank == 'ctx':
            a = c
        elif bank == 'both':
            a, l = c, c
        elif bank == 'diff':
            a, b = a + (c - b), b - (c - b)
        elif bank == 'ac':
            a, b = t.lerp(a, c, 0.5), b
        elif bank == 'reverse':
            a, b = b, a
        elif bank == 'lag':
            a, b = v[..., -3:-2, :], a
        elif bank == 'ind':
            l, r = k[..., -3:-2, :], l
        elif bank == 'single':
            a = b
        elif bank != 'skey':
            raise ValueError(bank)
        return t.cat((l, r), -2), t.cat((a, b), -2)

    def forward(self, x, mode, i, L, mask, store):
        tag, bank = plan(mode, i, L)
        q, k, v = self.heads(x)
        b, n, d = x.shape
        B = self.B
        if mode.startswith('dense_'):
            return self.add(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))
        if tag == 'kv':
            a, b, c, d = [z.view(1, -1, 1, 1) for z in self.mix.to(k.dtype).unbind(-1)]
            u, w = k * a + delay(k) * b, v * c + delay(v) * d
        else:
            u, w = op(k, v, tag)
        if bank in ('merge', 'exact') and i != L // 2:
            # The first block has no predecessors, so its two memory slots start at zero.
            def group(z):
                return z.unflatten(2, (-1, B))

            def overlap(z):
                return (
                    F.pad(z, (0, 0, 2, 0))
                    .unfold(2, B + 2, B)
                    .transpose(-1, -2)
                    .reshape(-1, 1, B + 2, 64)
                )

            def edge(z):
                carried = group(z)[:, :, :-1, -2:, :]
                return F.pad(carried, (0, 0, 0, 0, 1, 0))

            qq = F.pad(group(q), (0, 0, 2, 0)).view(-1, 1, B + 2, 64)
            vals = (
                overlap(w)
                if bank == 'merge'
                else t.cat([edge(v), group(w)], -2).reshape(-1, 1, B + 2, 64)
            )
            y = F.scaled_dot_product_attention(qq, overlap(u), vals, is_causal=True)
            return self.add(x, y[:, :, 2:, :].reshape_as(q))
        if bank in ('merge', 'exact'):
            bank = 'skey'
        y = local_attention(q, u, w, B)
        if mode.startswith('local_'):
            return self.add(x, y)
        glob = i == L // 2
        kk, vv = self.pack(*[z.unflatten(-2, (-1, B)) for z in (k, v, y)], bank)
        if store is not None:
            store.append((glob, tag, bank, k, v, u, w, kk, vv))
        if n > B:
            weights = self.near.repeat(1, 1, n // B - 1, 1).to(y.dtype)
            y = combine_history(q, y, kk, vv, B, glob, mask, weights)
        return self.add(x, y)


class LM(HybridBackbone):
    block_type = Block

    def forward(self, ids, mode='raw_skey', cache=None, last=False):
        n = ids.shape[1]
        B = self.B
        if n % B:
            ids = F.pad(ids, (0, (-n) % B))
        h = self.start(ids, 0)
        mask = history_mask(ids.shape[1], B, ids.device)
        for i, layer in enumerate(self.layers):
            h = layer(h, mode, i, len(self.layers), mask, cache)
        return F.linear(self.norm(h[:, n - 1 : n] if last else h[:, :n]), self.emb.weight)


def room():
    temp, free, busy, watts = wait_for_gpu(7000, 83, attempts=60, delay=2)
    return [temp, free, watts, busy]
