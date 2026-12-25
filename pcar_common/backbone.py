"""Shared byte Transformer layers and causal operations for PCAR v0.1."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ByteBlock(nn.Module):
    """Pre-norm block. The version-specific layer supplies its sequence mixer."""

    def __init__(self, d, depth, B):
        super().__init__()
        self.B, self.H, self.D = B, d // 64, 64
        self.alpha = (2 * depth) ** (-0.5)
        self.inorm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4 * d, bias=False),
            nn.GELU(approximate='tanh'),
            nn.Linear(4 * d, d, bias=False),
        )

    def heads(self, h):
        qkv = self.qkv(self.inorm(h)).view(*h.shape[:2], 3, self.H, self.D)
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)

    _pointwise = False

    def add(self, h, z):
        h = h + self.alpha * self.out(z.transpose(1, 2).reshape_as(h))
        if self._pointwise and not self.training and not torch.is_grad_enabled():
            a, b, _, d = self.ff
            if (
                h.device.type == 'cpu'
                and h.dtype == b.weight.dtype == torch.float32
                and not torch.is_autocast_enabled('cpu')
            ):
                y = torch.ops.mkldnn._linear_pointwise(a(h), b.weight, None, 'gelu', [], 'tanh')
                return h + self.alpha * d(y)
            if h.is_cuda and b.weight.dtype == torch.float32 and torch.is_autocast_enabled('cuda'):
                # Biasless cuBLASLt epilogue. A separate opt-in as its GELU
                # approximation and rounding need not match the reference.
                dtype = torch.get_autocast_dtype('cuda')
                m = a(h).flatten(0, 1).to(dtype)
                y = torch.ops.aten._addmm_activation(
                    m.new_zeros(b.out_features), m, b.weight.to(dtype).t(), use_gelu=True
                )
                return h + self.alpha * d(y.view(*h.shape[:2], -1))
        return h + self.alpha * self.ff(h)


class ByteBackbone(nn.Module):
    """Parameter order determines the random draws used at initialization."""

    block_type = ByteBlock
    compact_tail = False

    def __init__(self, d, depth, B=32):
        super().__init__()
        if d <= 0 or d % 64 or depth < 1 or B < 2:
            raise ValueError('Expected a width divisible by 64, positive depth and block >= 2')
        self.d, self.B = d, B
        self.emb = nn.Embedding(256, d)
        self.layers = nn.ModuleList(self.block_type(d, depth, B) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.register_buffer('freq', torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2)))

    def embed(self, ids, offset, scale):
        x = self.emb(ids)
        if scale:
            p = (torch.arange(ids.size(1), device=ids.device) + offset)[:, None] * self.freq
            x = x + scale * torch.cat([p.sin(), p.cos()], 1)
        return x

    def start(self, ids, offset):
        return self.embed(ids, offset, 0.04) * math.sqrt(self.d)


class HybridBlock(ByteBlock):
    """v0.1b/c retain the additional gates and buffers for checkpoint compatibility."""

    def __init__(self, d, depth, B):
        super().__init__(d, depth, B)
        step = torch.arange(B).float()
        for name, ratio in [
            ('taper', 1.0 / (2.0 + step)),
            ('front', 2.0 / (3.0 + step)),
            ('near', 1.0 / (2.0 + step)),
            ('soft', 0.5 / (1.5 + step)),
        ]:
            self.register_buffer(name, ratio.view(1, 1, -1, 1), persistent=False)
        self.g = nn.Parameter(torch.tensor([0.973, 0.805]).repeat(self.H, 1))

    _fused_mix = None

    _fused_relation = False

    def relation(self, h, arm):
        """Return directly before the autocast O projection or signal fallback."""
        if (
            not self._fused_relation
            or self._fused_mix is None
            or self.training
            or torch.is_grad_enabled()
            or not h.is_cuda
            or not torch.is_autocast_enabled('cuda')
            or torch.get_autocast_dtype('cuda') != torch.bfloat16
            or self.filter.dtype != torch.float32
            or self.gamma.dtype != torch.float32
            or not self.filter.is_contiguous()
            or not self.gamma.is_contiguous()
        ):
            return None
        kind = {'pair': 4, 'square': 5, 'center': 6}.get(arm)
        if kind is None:
            return None
        packed = self.qkv(self.inorm(h))
        if packed.dtype != torch.bfloat16 or not packed.is_contiguous():
            return None
        mixed = self._fused_mix(packed, self.filter, self.gamma, kind)
        return mixed.view(*h.shape[:2], self.H, self.D).transpose(1, 2)

    def c4(self, h):
        """Keep the packed projection for inference. Gradients always use PyTorch."""
        packed = self.qkv(self.inorm(h))
        q, k, v = packed.view(*h.shape[:2], 3, self.H, self.D).permute(2, 0, 3, 1, 4).unbind()
        if (
            self._fused_mix is not None
            and not torch.is_grad_enabled()
            and not self.training
            and packed.is_cuda
            and packed.dtype == torch.bfloat16
            and self.filter.dtype == torch.float32
            and packed.is_contiguous()
            and self.filter.is_contiguous()
        ):
            mixed = self._fused_mix(packed, self.filter)
            z = mixed.view(*h.shape[:2], self.H, self.D).transpose(1, 2)
        else:
            z = c4_mix(q, k, v, self.filter)
        return q, k, v, z


class HybridBackbone(ByteBackbone):
    block_type = HybridBlock

    def __init__(self, d, depth, B=32):
        super().__init__(d, depth, B)
        # Historical mix gates must not advance the RNG used for C4 initialization.
        devices = [torch.cuda.current_device()] if self.emb.weight.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            for layer in self.layers:
                a, b = torch.rand(layer.H, 2).unbind(-1)
                layer.mix = nn.Parameter(torch.stack([a, 1 - a, b, 1 - b], -1))

    def hybrid(self):
        for layer_id, layer in enumerate(self.layers):
            if (layer_id + 1) % 4:
                w = torch.randn(4, layer.H, 1, 64, device=layer.out.weight.device)
                layer.filter = nn.Parameter(w * 0.5)
        return self

    def prepare_c4(self, corrected):
        self.hybrid()
        if corrected:
            for layer in self.layers[1::4]:
                layer.gamma = nn.Parameter(layer.out.weight.new_full((layer.H, 1, 64), 1.0))
        return self


def fixed_values(v, previous=None):
    """Return local values and a view of the last two raw values. Clone only for storage."""
    padded = F.pad(v, (0, 0, 2, 0)) if previous is None else torch.cat([previous, v], dim=-2)
    a, b = padded[..., 1:-1, :], padded[..., :-2, :]
    return torch.addcmul(a, a, b), padded[..., -2:, :]


def local_attention(q, k, v, block):
    """Split time into independent causal blocks, keeping heads in the SDPA head axis."""
    batch, heads, length, width = q.shape
    if block <= 0 or not length or length % block:
        # A reshape can otherwise silently combine separate sequences or heads.
        raise ValueError('Pad each sequence to a positive multiple of the attention block')
    if heads > 1 and length > block:
        # Projected [N,T,3,H,D] views can split N*T into blocks without
        # copying three entire head-major tensors. No block sees another.
        def tiles(x):
            return x.transpose(1, 2).reshape(-1, block, heads, width).transpose(1, 2)

        z = F.scaled_dot_product_attention(tiles(q), tiles(k), tiles(v), is_causal=True)
        return z.transpose(1, 2).reshape(batch, length, heads, width).transpose(1, 2)
    local = [x.reshape(-1, 1, block, width) for x in (q, k, v)]
    return F.scaled_dot_product_attention(*local, is_causal=True).view_as(q)


def partial_attention(q, k, v, block):
    """Apply causal attention to the final incomplete block separately."""
    tail = q.size(2) % block
    if not tail:
        return local_attention(q, k, v, block)
    end = F.scaled_dot_product_attention(
        q[:, :, -tail:], k[:, :, -tail:], v[:, :, -tail:], is_causal=True
    )
    if tail == q.size(2):
        return end
    first = local_attention(q[:, :, :-tail], k[:, :, :-tail], v[:, :, :-tail], block)
    return torch.cat((first, end), 2)


def online_history(q, key, value, block, tile):
    """Bound mask memory by tile * 2 * num_blocks. SDPA streams completed K/V.
    A tile reads only slots preceding its last query. The row mask excludes
    slots completed inside that tile until the corresponding boundary.
    """
    if tile <= 0:
        raise ValueError('Expected a positive query tile size')
    key, value = key.flatten(2, 3), value.flatten(2, 3)
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    cols = torch.arange(key.size(2), device=q.device) // 2
    for lo in range(0, q.size(2), tile):
        hi = min(lo + tile, q.size(2))
        n = 2 * ((hi - 1 + block) // block)
        rows = torch.arange(lo + block, hi + block, device=q.device) // block
        allowed = rows[:, None] > cols[None, :n]
        result[:, :, lo:hi] = F.scaled_dot_product_attention(
            q[:, :, lo:hi], key[:, :, :n], value[:, :, :n], attn_mask=allowed
        )
    return result


def history_mask(length, block, device):
    rows = torch.arange(block, max(block, length), device=device) // block
    cols = torch.arange(2 * (length // block), device=device) // 2
    return rows[:, None] > cols[None, :]


def combine_history(q, y, key, value, block, global_layer, mask, weights):
    """Read two slots per completed block, or only the preceding block."""
    if q.size(2) <= block:
        return y
    rest = q[:, :, block:]
    if global_layer and isinstance(mask, int):
        z = online_history(rest, key, value, block, mask)
    elif global_layer:
        z = F.scaled_dot_product_attention(
            rest, key.flatten(2, 3), value.flatten(2, 3), attn_mask=mask
        )
    else:
        r = rest.unflatten(2, (-1, block)).flatten(0, 2).unsqueeze(1)
        a, b = [x[:, :, :-1].flatten(0, 2).unsqueeze(1) for x in (key, value)]
        z = F.scaled_dot_product_attention(r, a, b).reshape_as(rest)
    return torch.cat([y[:, :, :block], torch.lerp(y[:, :, block:], z, weights)], 2)


def c4_mix(q, k, v, taps):
    """The order of the four additions affects BF16 rounding."""
    a, b, c, d = taps.to(v.dtype).unbind(0)
    if not torch.is_grad_enabled() and q.dtype == k.dtype == v.dtype:
        # Only the accumulator owns its storage. The shifted slices share x.
        x = k * v
        y = x * a
        y[:, :, 1:].add_(x[:, :, :-1] * b)
        y[:, :, 2:].add_(x[:, :, :-2] * c)
        y[:, :, 3:].add_(x[:, :, :-3] * d)
        return y.mul_(q)
    x = F.pad(k * v, (0, 0, 3, 0))
    return q * (x[:, :, 3:] * a + x[:, :, 2:-1] * b + x[:, :, 1:-2] * c + x[:, :, :-3] * d)


def c4_residual(q, k, v, gain, mode, skip=3):
    """v0.1c causal correction with up to three history entries already in K and V."""
    a, b, c, d = [k[:, :, 3 - j : k.size(2) - j] for j in range(4)]
    A, B, C, D = [v[:, :, 3 - j : v.size(2) - j] for j in range(4)]
    if mode == 'v15':
        u, w = a - c, B - D
        y = (0.0625 * gain) * ((u + w).square() - (u - w).square())
    else:
        if mode == 'free':
            u = a + gain[1] * b + gain[2] * c + gain[3] * d
            w = B + gain[4] * A + gain[5] * C + gain[6] * D
            gain = gain[0]
        elif mode == 'sum':
            u, w = a + (b + c + d) / 3, B + (A + C + D) / 3
        else:
            u, w = a - (b + c + d) / 3, B - (A + C + D) / 3
        g = (0.375 * gain) * (1 + 0.5 * q[:, :, skip:].tanh())
        if mode == 'diff':
            r = (u.square() - w.square()) * 0.5
        else:
            plus, minus = (u + w).square(), (u - w).square()
            r = 0.25 * (plus + minus if mode == 'energy' else plus - minus)
        y = g * r
    return F.pad(y, (0, 0, skip, 0)) if skip else y
