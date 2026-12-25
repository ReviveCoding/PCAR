"""Stream Qwen2.5-7B-Instruct layers and cache the final query for each readout."""

import base64
import os
import time
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
from .integrity import sha
from .runtime import sync
from .experiment import source_hashes


def encode(a, dtype):
    a = np.array(a, dtype=dtype)
    return base64.b64encode(a.tobytes()).decode('ascii')


def norm(x, w):
    a = x.float()
    return (a * (a.square().mean(-1, keepdim=True) + 1.0e-6).rsqrt()).to(x.dtype) * w


def rope(x, c, s):
    a, b = x.chunk(2, -1)
    return x * c + t.cat((-b, a), -1) * s


def _embed_rows(table, ids, device):
    """Gather unique rows from the CPU mapping before transferring any weights."""
    ids = np.asarray(ids, dtype=np.int64)
    tokens, inverse = np.unique(ids.reshape(-1), return_inverse=True)
    selected = table.index_select(0, t.from_numpy(tokens))
    weight = selected.to(device=device, dtype=t.bfloat16)
    index = t.from_numpy(inverse.reshape(ids.shape)).to(device)
    return F.embedding(index, weight)


class Reader:
    def __init__(self, path):
        self.d = path
        j = json.loads((path / 'model.safetensors.index.json').read_text())
        self.ix = j['weight_map']
        assert j['metadata']['total_size'] == 15231233024

    def embed(self, ids):
        from safetensors import safe_open

        key = 'model.embed_tokens.weight'
        with safe_open(str(self.d / self.ix[key]), framework='pt', device='cpu') as stream:
            return _embed_rows(stream.get_tensor(key), ids, 'cuda')

    def read(self, keys):
        from safetensors import safe_open

        groups = {}
        r = {}
        for k in keys:
            groups.setdefault(self.ix[k], []).append(k)
        for file, items in groups.items():
            with safe_open(str(self.d / file), framework='pt', device='cpu') as stream:
                for k in items:
                    r[k] = stream.get_tensor(k).to(device='cuda', dtype=t.bfloat16)
        return r

    def layer(self, j):
        p = f'model.layers.{j}.'
        return {
            k[len(p) :]: a for k, a in self.read([k for k in self.ix if k.startswith(p)]).items()
        }


class LayerReader:
    """Prefetch one layer on a separate stream while the current layer runs."""

    def __init__(self, reader, prefetch=False, fraction=0.32):
        self.reader = reader
        self.fraction = fraction
        self.prefetch = prefetch
        self.pending = None
        self.pool = None
        self.issued = 0

    def __enter__(self):
        if self.prefetch:
            self.device = t.cuda.current_device()
            self.stream = t.cuda.Stream(device=self.device)
            self.pool = ThreadPoolExecutor(max_workers=1)
        return self

    @t.inference_mode()
    def _read(self, index):
        with t.cuda.device(self.device), t.cuda.stream(self.stream):
            weights = self.reader.layer(index)
            return weights, self.stream.record_event()

    def get(self, index, *, lookahead=False):
        if self.pending is None:
            weights = self.reader.layer(index)
        else:
            expected, task = self.pending
            if expected != index:
                raise ValueError('Unexpected layer order')
            self.pending = None
            weights, ready = task.result()
            stream = t.cuda.current_stream(self.device)
            stream.wait_event(ready)
            for w in weights.values():
                w.record_stream(stream)
        if lookahead and self.pool is not None and index < 27:
            # Allow one more layer (~450 MiB) only with ample remaining scratch space.
            free, total = t.cuda.mem_get_info()
            if (
                free > 4608 * 2**20
                and t.cuda.memory_allocated() + 1536 * 2**20 < total * self.fraction
            ):
                self.pending = index + 1, self.pool.submit(self._read, index + 1)
                self.issued += 1
        return weights

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.stream.synchronize()


def attention(q, k, v, gqa=False):
    """Only request native grouped attention when a suitable backend is available."""
    if gqa and q.is_cuda and q.dtype in (t.bfloat16, t.float16) and t.cuda.is_available():
        from torch.nn.attention import SDPBackend, sdpa_kernel

        if (
            t.cuda.get_device_capability(q.device)[0] >= 8
            and t.backends.cuda.is_flash_attention_available()
        ):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    if gqa:
        # Some Windows builds lack flash. Pass a stride-zero head axis
        # to SDPA, keeping only a single group of seven query heads live.
        outputs = []
        for i, group in enumerate(q.split(7, dim=1)):
            kg = k[:, i : i + 1].expand(-1, 7, -1, -1)
            vg = v[:, i : i + 1].expand(-1, 7, -1, -1)
            outputs.append(F.scaled_dot_product_attention(group, kg, vg, is_causal=True))
        return t.cat(outputs, 1)
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(7, 1), v.repeat_interleave(7, 1), is_causal=True
    )


def qkv(w, x, rot):
    n, T, d = x.shape
    c, s = [z[None, None, :T] for z in rot]
    x = norm(x, w['input_layernorm.weight'])

    def proj(a):
        p = 'self_attn.' + a + '_proj'
        return F.linear(x, w[p + '.weight'], w[p + '.bias']).view(n, T, -1, 128).transpose(1, 2)

    return rope(proj('q'), c, s), rope(proj('k'), c, s), proj('v')


def finish(w, x, a):
    y = x + F.linear(a, w['self_attn.o_proj.weight'])
    z = norm(y, w['post_attention_layernorm.weight'])
    lin = lambda a, m: F.linear(a, w['mlp.' + m + '_proj.weight'])
    return y + lin(F.silu(lin(z, 'gate')) * lin(z, 'up'), 'down')


def block(w, x, rot, verify=False, *, projected=None, gqa=False):
    # The extraction path already has the final projection for the adapter.
    q, k, v = qkv(w, x, rot) if projected is None else projected
    a = attention(q, k, v, gqa)
    e = 0
    if verify:
        k, v = [z[:2].repeat_interleave(7, 1) for z in (k, v)]
        ref = (q[:2].float() @ k[:2].float().transpose(-1, -2) / 128**0.5).masked_fill(
            t.ones(x.size(1), x.size(1), dtype=t.bool, device=x.device).triu(1), -t.inf
        ).softmax(-1) @ v[:2].float()
        e = float((a[:2].float() - ref).norm() / ref.norm())
        assert e < 0.02, e
    return finish(w, x, a.transpose(1, 2).reshape_as(x)), e


def head(path, reader=None):
    from safetensors import safe_open

    r = reader if reader is not None else Reader(path)
    w = r.read(['model.norm.weight'])
    with safe_open(str(path / r.ix['lm_head.weight']), framework='pt', device='cpu') as u:
        w['ab'] = u.get_slice('lm_head.weight')[32:34].to(device='cuda', dtype=t.bfloat16)
    return w


def scores(w, y):
    o = F.linear(norm(y, w['model.norm.weight']), w['ab']).float()
    return o[..., 1] - o[..., 0]


def rotation(T, device='cuda'):
    a = t.arange(T, device=device).float()[:, None] * (
        1000000 ** (-t.arange(0, 128, 2, device=device).float() / 128)
    )
    a = t.cat([a, a], -1)
    return a.cos().bfloat16(), a.sin().bfloat16()


@t.inference_mode()
def extract(d, target, z, room, *, batch, memory_fraction, initial_free, output, groups, sources):
    from safetensors.torch import save_file

    t.set_num_threads(1)
    d, target, z = Path(d), Path(target), Path(z)
    r = Reader(d)
    prefetch = os.getenv("PCAR_PREFETCH") == "1"
    gqa = os.getenv("PCAR_GQA") == "1"
    t.cuda.set_per_process_memory_fraction(memory_fraction)
    fn, info_path = Path(output), Path(groups)
    for file in (fn, info_path, target):
        if file.exists():
            raise FileExistsError(file)
    rows, meta = json.loads(z.read_bytes())
    expected = {
        'tokens12.tmp': 'bee9d10321d439f5176a38f52f25f78d2c29112714069326b05ccbedf8c1460c',
        'pairs15.tmp': 'dfa14eb8bef8c6a60d57eea3f6664b3eca269b981b74268e5344917eff0aa1e6',
        'tasks16.tmp': '42f0660e8fa4b7ac9904fc3e7e3ee92147800f81f2a728ed84509984c67e4d1a',
    }
    if (z.name != 'tokens12.tmp' and len(rows) != 2304) or not (
        meta['input'] == expected[z.name] == sha(json.dumps(rows).encode())
    ):
        raise ValueError(f'Unexpected source: {z}')

    def log(**data):
        with target.open('a') as f:
            f.write(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')

    log(
        tag='config',
        room=room(initial_free),
        gpu=t.cuda.get_device_name(),
        torch=t.__version__,
        prefetch=prefetch,
        gqa=gqa,
        revision=d.name,
        meta=meta,
        batch=batch,
        common=source_hashes(),
        code={p: sha(Path(p).read_bytes()) for p in sources},
        assets={
            p: sha((d / p).read_bytes())
            for p in ['config.json', 'tokenizer.json', 'model.safetensors.index.json']
        },
    )
    b = len(rows)
    T = max(len(s[-1]) for s in rows)
    order = sorted(range(b), key=lambda i: len(rows[i][-1]))
    lens = [len(rows[i][-1]) for i in order]
    ids = np.zeros((b, T), dtype='int64')
    for i, j in enumerate(order):
        ids[i, : lens[i]] = rows[j][-1]
    start = sync()
    rot = rotation(T)
    x = r.embed(ids)
    batches = []
    for a in range(0, b, batch):
        u = min(a + batch, b)
        batches.append((a, u, min(T, (lens[u - 1] + 7) // 8 * 8)))
    with LayerReader(r, prefetch, memory_fraction) as layers:
        for j in range(27):
            if not prefetch:
                t.cuda.empty_cache()
            stats = room()
            start_load = time.perf_counter()
            w = layers.get(j, lookahead=prefetch and stats[1] > 6400)
            # In overlap mode, load is exposed host wait. Do not charge a
            # device-wide sync for transfers scheduled on the other stream.
            if not prefetch:
                sync()
            mid = time.perf_counter()
            e = 0.0
            for a, u, n in batches:
                xx, e0 = block(w, x[a:u, :n], rot, a == 0, gqa=gqa)
                x[a:u, :n] = xx
                e = max(e, e0)
            assert t.isfinite(x[:, -1]).all()
            del w, xx
            elapsed = time.perf_counter() - mid
            log(
                tag='layer',
                j=j,
                delta=e,
                load=mid - start_load,
                compute=elapsed,
                room=stats,
                peak=t.cuda.max_memory_allocated(),
            )
            print(j, round(elapsed, 3), stats[:2], flush=True)
        if not prefetch:
            t.cuda.empty_cache()
        stats = room()
        st = time.perf_counter()
        w = layers.get(27)
        hh = head(d, r)
        mid = sync()
    # Emit original row order directly. Never allocate a second full K or V
    # tensor on the host for unsorting, or copy lengths back from the GPU.
    original = t.tensor(order, device='cpu')
    ends = t.tensor(lens, device='cpu') - 1
    save = {'ell': t.empty_like(ends).index_copy_(0, original, ends)}
    lengths = ends.to('cuda')
    indices = t.arange(min(batch, b), device='cuda')
    for a, u, _ in batches:
        z = x[a:u]
        length, idx = lengths[a:u], indices[: u - a]
        q, k, v = qkv(w, z, rot)
        q1 = q.transpose(1, 2)[idx, length]
        dense, e0 = block(w, z, rot, a == 0, projected=(q, k, v), gqa=gqa)
        if a == 0:
            e = e0
        gap = scores(hh, dense[idx, length])
        for key, value in dict(x=z[idx, length], q=q1, k=k, v=v, full=gap).items():
            if key not in save:
                save[key] = t.empty((b, *value.shape[1:]), dtype=value.dtype, device='cpu')
            save[key].index_copy_(0, original[a:u], value.cpu())
        del q, k, v, dense
    end = sync()
    log(
        tag='layer',
        j=27,
        delta=e,
        load=mid - st,
        compute=end - mid,
        room=stats,
        peak=t.cuda.max_memory_allocated(),
        elapsed=end - start,
    )
    del x, w, z
    save_file(save, str(fn))
    info = [[a, g, y, len(ids)] for a, g, y, ids in rows]
    info_path.write_text(json.dumps(info, separators=(',', ':')))
    log(
        tag='end',
        prefetched=layers.issued,
        shape=[b, T],
        groups=sha(info_path.read_bytes()),
        file=fn.stat().st_size,
        secs=sync() - start,
    )
