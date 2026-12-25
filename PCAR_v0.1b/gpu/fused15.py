"""Compile the C4 kernels before graph capture and launch on the PyTorch stream."""

import os, sys, ctypes as c
from pathlib import Path
from functools import lru_cache
import torch as t

if __package__:
    from .select15 import Model, F
    from . import bins14
else:
    from select15 import Model, F
    import bins14
from pcar_common.backbone import local_attention

P = c.c_void_p


def checked(ret, op):
    if ret:
        raise RuntimeError(op + ' returned ' + str(ret))


@lru_cache(None)
def compile_kernel(device):
    if os.name == 'nt':
        link = Path(t.__file__).parent / 'lib'
        nv = c.WinDLL(str(link / 'nvrtc64_120_0.dll'))
        cu = c.WinDLL('nvcuda.dll')
    else:
        nv = c.CDLL('libnvrtc.so.12')
        cu = c.CDLL('libcuda.so.1')
    src = Path(__file__).with_name('fused15.cu').read_bytes()
    prog = P()
    checked(nv.nvrtcCreateProgram(c.byref(prog), src, b'fused15.cu', 0, None, None), 'create')
    major, minor = t.cuda.get_device_capability(device)
    options = (c.c_char_p * 3)(
        f'--gpu-architecture=sm_{major}{minor}'.encode(), b'--std=c++14', b'--fmad=false'
    )
    status = nv.nvrtcCompileProgram(prog, len(options), options)
    if status:
        size = c.c_size_t()
        nv.nvrtcGetProgramLogSize(prog, c.byref(size))
        err = c.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(prog, err)
        raise RuntimeError(err.value.decode())
    n = c.c_size_t()
    checked(nv.nvrtcGetCUBINSize(prog, c.byref(n)), 'size')
    cub = c.create_string_buffer(n.value)
    checked(nv.nvrtcGetCUBIN(prog, cub), 'cub')
    checked(nv.nvrtcDestroyProgram(c.byref(prog)), 'destroy')
    mod = P()
    checked(cu.cuModuleLoadData(c.byref(mod), cub), 'load')
    ops = []
    for name in (b'forward15', b'backward15', b'tap15'):
        fp = P()
        checked(cu.cuModuleGetFunction(c.byref(fp), mod, name), 'kernel')
        ops.append(fp)
    ctx = P()
    checked(cu.cuCtxGetCurrent(c.byref(ctx)), 'get current CUDA context')
    if not ctx.value:
        raise RuntimeError('PyTorch context required')
    return cu, mod, ops, nv, ctx


def launch(back, buf, dim):
    x = buf[0]
    cu, mod, ops, nv, ctx = compile_kernel(x.device.index)
    assert all(z.is_contiguous() and z.device == x.device for z in buf)
    args = [P(z.data_ptr()) for z in buf] + [c.c_int(a) for a in dim]
    array = (P * len(args))(*[c.addressof(a) for a in args])
    stream = P(t.cuda.current_stream(x.device).cuda_stream)
    # Autograd can run in a worker thread with no current driver context.
    # Bind the original PyTorch context for this launch only and restore the caller.
    now = P()
    checked(cu.cuCtxGetCurrent(c.byref(now)), 'current before launch')
    change = now.value != ctx.value
    if change:
        checked(cu.cuCtxPushCurrent_v2(ctx), 'push')
    try:
        checked(
            cu.cuLaunchKernel(
                ops[back], (dim[2] + 255) // 256, 1, 1, 256, 1, 1, 0, stream, array, None
            ),
            'launch',
        )
    finally:
        if change:
            prev = P()
            checked(cu.cuCtxPopCurrent_v2(c.byref(prev)), 'pop')
            assert prev.value == ctx.value


def warmup(device):
    with t.cuda.device(device):
        compile_kernel(device.index)


def mix_inference(x, w, gain=None, kind=0):
    """Modes 4 to 6 add the correction before rounding for the output projection."""
    batch, length, packed = x.shape
    width = packed // 3
    count = batch * length * width
    if not (0 < count and 5 * count < 2**31 and w.numel() == 4 * width):
        raise ValueError('Invalid CUDA mixer size')
    if (
        width * 3 != packed
        or x.dtype != t.bfloat16
        or w.dtype != t.float32
        or kind not in (0, 4, 5, 6)
        or (kind and (gain is None or gain.numel() != width or gain.dtype != t.float32))
    ):
        raise ValueError('Invalid mixer dtype, relation or width')
    out = x.new_empty(batch, length, width)
    # Kind 0 never dereferences the gain pointer.
    launch(0, [x, w, gain if kind else w, out], (width, length, count, kind))
    return out


class Op(t.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, g, kind):
        b, n, m = x.shape
        d = m // 3
        count = b * n * d
        assert x.dtype == t.bfloat16 and w.dtype == g.dtype == t.float32
        ctx.compact = kind >= 8
        if ctx.compact:
            kind -= 8
        assert kind in (0, 1, 2, 3, 4, 5) and (not kind or g.numel() == d)
        assert w.numel() == d * 4 and d * 3 == m and count > 0 and count * 5 < 2**31
        out = x.new_empty((b, n, d))
        ctx.dim = (d, n, count, kind)
        launch(0, [x, w, g, out], ctx.dim)
        ctx.save_for_backward(x, w, g)
        return out

    @staticmethod
    def backward(ctx, dz):
        x, w, g = ctx.saved_tensors
        d, n, count, kind = ctx.dim
        assert dz.dtype == t.bfloat16 and dz.shape == (*x.shape[:2], d)
        dx = t.empty_like(x)
        if ctx.compact:
            dz = dz.contiguous()
            plane = w.new_empty(count // d, d)
            launch(1, [x, w, g, dz, dx, plane], (d, n, count, kind + 8))
            dg = plane.sum(0).reshape_as(g) if kind else None
            dw = t.empty_like(w)
            for j in range(4):
                launch(2, [x, dz, plane], (d, n, count, j))
                t.sum(plane, dim=0, out=dw.view(4, d)[j])
            return dx, dw, dg, None
        tmp = w.new_empty(5 if kind else 4, count // d, d)
        launch(1, [x, w, g, dz.contiguous(), dx, tmp], ctx.dim)
        tap = tmp.sum(1)
        return dx, tap[:4].reshape_as(w), tap[4].reshape_as(g) if kind else None, None


class Fused(Model):
    compact_backward = False

    def configure(self, mode):
        self.prepare('c4/none' if mode in ('short', 'c4/none') else 'c4/pair')
        self.register_buffer('zero_gain', t.zeros(self.d, device=self.emb.weight.device))
        return self

    def forward(self, ids, mode='c4/pair', trace=None):
        n = ids.size(1)
        B = 128
        if n % B:
            ids = F.pad(ids, (0, (-n) % B))
        x = self.start(ids, 0)
        for i, l in enumerate(self.layers):
            if (i + 1) % 4 == 0:
                q, k, v = l.heads(x)
                if mode == 'short':
                    z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    z = local_attention(q, k, v, B)
                    if i == 11 and mode.startswith('memory/') and q.size(2) > B:
                        with t.autocast(q.device.type, enabled=False):
                            r = bins14.prefix(q, k, v, 32, 8)
                        zz = t.lerp(
                            z[:, :, 32:].unflatten(-2, (-1, 32)), r, l.near.to(z.dtype).unsqueeze(2)
                        )
                        z = t.cat((z[:, :, :32], zz.flatten(-3, -2)), 2)
            else:
                kind = 0
                if i % 4 == 1 and mode != 'short':
                    kind = {'none': 0, 'pair': 1, 'square': 2, 'fast': 3}[mode.split('/')[1]]
                if kind in (1, 2) and t.is_autocast_enabled('cuda'):
                    kind += 3
                z = Op.apply(
                    l.qkv(l.inorm(x)),
                    l.filter,
                    getattr(l, 'gamma', self.zero_gain),
                    kind + 8 * self.compact_backward,
                )
                z = z.view(*x.shape[:2], l.H, 64).transpose(1, 2)
            x = l.add(x, z)
        return F.linear(self.norm(x[:, :n]), self.emb.weight)
