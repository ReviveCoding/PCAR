"""PCAR v0.1a. Fixed V transformation, a local two-slot memory, and one global layer."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import torch
from torch.nn import functional as F
from pcar_common.backbone import (
    ByteBlock,
    ByteBackbone,
    combine_history,
    fixed_values,
    history_mask,
    local_attention,
)

__version__ = '0.1a'


def local_values(v, previous=None):
    """Return transformed local values and the two latest raw vectors for the next chunk."""
    if v.ndim < 2 or not v.shape[-2]:
        raise ValueError('Expected a nonempty time dimension')
    if previous is not None and previous.shape != (*v.shape[:-2], 2, v.shape[-1]):
        raise ValueError('Expected two raw history values')
    values, history = fixed_values(v, previous)
    return values, history.clone()


def _history_weights(count, block, device):
    if count < 2:
        return None
    weight = 1.0 / (2.0 + torch.arange(block, device=device).float())
    return weight.repeat(count - 1).view(1, 1, -1, 1)


def hierarchical(q, k, v, layer, depth, block=32, *, weights=None, prompt=None, tile=0):
    """Attention on Q,K,V with shape [batch, heads, time, channels], no padding in input."""
    if (
        q.ndim != 4
        or not q.size(2)
        or q.shape != k.shape
        or q.shape != v.shape
        or block < 2
        or not 0 <= layer < depth
    ):
        raise ValueError('Invalid input shape or layer')
    n = q.size(2)
    if n % block:
        q, k, v = [F.pad(t, (0, 0, 0, -n % block)) for t in (q, k, v)]
    count = q.size(2) // block
    w, _ = fixed_values(v)
    if prompt is not None:
        prompt.append(k, v, w)
    y = local_attention(q, k, w, block)
    if count == 1:
        return y[:, :, :n]
    key, value = [t.unflatten(2, (count, block))[:, :, :, -2:, :] for t in (k, v)]
    global_layer = layer == depth // 2
    mask = None
    if global_layer:
        mask = (
            tile
            if tile and not torch.is_grad_enabled()
            else history_mask(q.size(2), block, q.device)
        )
    if weights is None:
        weights = _history_weights(count, block, q.device)
    return combine_history(q, y, key, value, block, global_layer, mask, weights.to(y.dtype))[
        :, :, :n
    ]


class Block(ByteBlock):
    history_tile = 0

    def __init__(self, d, depth, block):
        super().__init__(d, depth, block)

    def forward(self, x, layer, depth, cache=None, *, weights=None):
        q, k, v = self.heads(x)
        prompt = cache if isinstance(cache, _PromptCache) else None
        if cache is not None and prompt is None:
            cache.append((k, v))
        return self.add(
            x,
            hierarchical(
                q,
                k,
                v,
                layer,
                depth,
                self.B,
                weights=weights,
                prompt=prompt,
                tile=0 if self.training else self.history_tile,
            ),
        )


class LM(ByteBackbone):
    """Byte language model. Use one independent unpadded document per row."""

    block_type = Block

    def __init__(self, d=192, depth=5, B=32):
        super().__init__(d, depth, B)

    def forward(self, ids, *, last=False, cache=None):
        n = ids.size(1)
        if not n:
            raise ValueError('Empty sequence')
        if n % self.B:
            ids = F.pad(ids, (0, -n % self.B))
        x = self.start(ids, 0)
        weights = _history_weights(ids.size(1) // self.B, self.B, ids.device)
        # Older PyTorch builds fall back to the per-layer conversion in hierarchical.
        if (
            weights is not None
            and x.dtype == torch.float32
            and hasattr(torch, 'get_autocast_dtype')
            and torch.is_autocast_enabled(x.device.type)
        ):
            weights = weights.to(torch.get_autocast_dtype(x.device.type))
        for i, layer in enumerate(self.layers):
            x = layer(x, i, len(self.layers), cache, weights=weights)
        return F.linear(self.norm(x[:, n - 1 : n] if last else x[:, :n]), self.emb.weight)


class _PromptCache:
    """Keep only the slots needed for decoding as each prompt layer completes."""

    def __init__(self, net, length):
        self.state = []
        self.B = net.B
        self.middle = len(net.layers) // 2
        self.length = length
        self.boundary = length - length % self.B

    def append(self, k, v, w):
        start, end = self.boundary, self.length

        def remote(tensor):
            if len(self.state) == self.middle and start:
                slots = tensor.unflatten(2, (-1, self.B))[:, :, : start // self.B, -2:, :]
                return slots.clone(memory_format=torch.contiguous_format).flatten(2, 3)
            return tensor[:, :, max(0, start - 2) : start].clone()

        # The attention path has already transformed the tail. At an exact block
        # boundary the latest two remote values are also the raw local history.
        K, V = remote(k), remote(v)
        if start == end:
            history = V[:, :, -2:]
        elif end == 1:
            history = F.pad(v[:, :, :1], (0, 0, 1, 0))
        else:
            history = v[:, :, end - 2 : end].clone()
        self.state.append([k[:, :, start:end].clone(), w[:, :, start:end].clone(), K, V, history])


class _Slots:
    """Private per-layer decode buffers. State entries are views until the next step."""

    def __init__(self, state, block, middle):
        k, w, K, V, history = state
        shape = (*k.shape[:2], block, k.size(-1))
        self.local = k.new_empty((2, *shape))
        self.local[0, :, :, : k.size(2)].copy_(k)
        self.local[1, :, :, : w.size(2)].copy_(w)
        self.windows = [
            (a, b, a[:, :, -1:], b[:, :, -1:])
            for a, b in (
                (self.local[0, :, :, :n], self.local[1, :, :, :n]) for n in range(1, block + 1)
            )
        ]
        self.middle = middle
        self.remote = None
        self.values = history.new_empty((*history.shape[:2], block + 2, history.size(-1)))
        self.values[:, :, k.size(2) : k.size(2) + 2].copy_(history)
        self.steps = [
            (
                self.values[:, :, i : i + 1],
                self.values[:, :, i + 1 : i + 2],
                self.values[:, :, i + 2 : i + 3],
                self.values[:, :, i + 1 : i + 3],
            )
            for i in range(block)
        ]

    def push(self, idx, k, v):
        a, b, dest, history = self.steps[idx]
        keys, values, kd, vd = self.windows[idx]
        kd.copy_(k)
        torch.addcmul(b, b, a, out=vd)
        dest.copy_(v)
        return keys, values, history

    def finish(self, K, V, key, history):
        used = K.size(2) if self.middle else 0
        if self.remote is None or self.remote.size(3) < used + 2:
            size = max(used + 2, 2 * used)
            self.remote = key.new_empty((2, *key.shape[:2], size, key.size(-1)))
            if used:
                self.remote[0, :, :, :used].copy_(K)
                self.remote[1, :, :, :used].copy_(V)
        a, b = self.remote[:, :, :, : used + 2].unbind()
        a[:, :, -2:].copy_(key)
        b[:, :, -2:].copy_(history)
        self.values[:, :, :2].copy_(history)
        return a, b


class Decoder:
    """Inference with two raw local values and two raw K,V slots per completed block."""

    @torch.no_grad()
    def __init__(self, net, ids, *, buffered=False):
        self.net = net
        self.n = ids.size(1)
        cache = _PromptCache(net, self.n)
        self.logits = net(ids, last=True, cache=cache)
        self.state = cache.state
        self._slots = (
            [_Slots(s, net.B, i == cache.middle) for i, s in enumerate(self.state)]
            if buffered
            else None
        )

    @torch.no_grad()
    def step(self, token):
        """Consume one token per row. Returns the following byte logits [batch,1,256]."""
        if token.shape != self.logits.shape[:2]:
            raise ValueError('Expected one new byte per sequence')
        x = self.net.start(token, self.n)
        idx = self.n % self.net.B
        for i, layer in enumerate(self.net.layers):
            kbuf, wbuf, K, V, history = self.state[i]
            q, k, v = layer.heads(x)
            # A single new value contributes only to the next step's history.
            slots = self._slots[i] if self._slots is not None else None
            if slots is not None:
                if slots.local.dtype != v.dtype:
                    raise ValueError('Buffered decoding requires a fixed dtype')
                kbuf, wbuf, history = slots.push(idx, k, v)
            elif history.dtype == v.dtype:
                older, recent = history.split(1, 2)
                w = torch.addcmul(recent, recent, older)
                history = torch.cat([recent, v], 2)
            else:
                w, history = local_values(v, history)
            if slots is None:
                kbuf = torch.cat([kbuf, k], 2)
                wbuf = torch.cat([wbuf, w], 2)
            y = F.scaled_dot_product_attention(q, kbuf, wbuf)
            if K.size(2):
                z = F.scaled_dot_product_attention(q, K, V)
                y = torch.lerp(y, z, 1.0 / (2.0 + idx))
            if idx == self.net.B - 1:
                new = kbuf[:, :, -2:, :]
                if slots is not None:
                    K, V = slots.finish(K, V, new, history)
                    history = V[:, :, -2:]
                elif i == len(self.net.layers) // 2:
                    K, V = torch.cat([K, new], 2), torch.cat([V, history], 2)
                    history = V[:, :, -2:]
                else:
                    K, V = new.clone(), history
                # A zero-length slice would keep the completed block's storage alive.
                kbuf = kbuf.new_empty((*kbuf.shape[:2], 0, kbuf.size(-1)))
                wbuf = wbuf.new_empty(kbuf.shape)
            self.state[i] = [kbuf, wbuf, K, V, history]
            x = layer.add(x, y)
        self.n += 1
        self.logits = F.linear(self.net.norm(x), self.net.emb.weight)
        return self.logits
