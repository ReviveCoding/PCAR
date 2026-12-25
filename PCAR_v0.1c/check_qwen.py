"""Compare frozen Qwen margins and readout features on the original batches."""

import argparse, base64, hashlib, importlib.util, json, os, sys, zlib
from pathlib import Path
import numpy as np
import torch as t
from pcar import LastQueryResidual
from check_inputs import lines, require

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'gpu'))
import stream16 as backend
import head16
from pcar_common.stream import LayerReader
from pcar_common.runtime import sync


def sample(name, path):
    rows, meta = json.loads((path / name).read_bytes())
    key = {
        'pairs15.tmp': 'dfa14eb8bef8c6a60d57eea3f6664b3eca269b981b74268e5344917eff0aa1e6',
        'tasks16.tmp': '42f0660e8fa4b7ac9904fc3e7e3ee92147800f81f2a728ed84509984c67e4d1a',
    }[name]
    require(
        len(rows) == 2304
        and hashlib.sha256(json.dumps(rows).encode()).hexdigest() == key == meta['input'],
        name,
    )
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][3]))
    # The two original extractors used different sorted-batch sizes. Keep complete
    # original batches, including the final short group, even in a sample run.
    requested = {i for n in (0, 24, 48, 71) for i in range(n * 32, (n + 1) * 32)}
    size = 32 if name == 'pairs15.tmp' else 20
    samples = []
    groups = []
    for start in sorted({i // size * size for i in requested}):
        selected = order[start : start + size]
        groups.append((len(samples), len(samples) + len(selected)))
        for i in selected:
            if name == 'pairs15.tmp':
                index = 1024 + 2 * (i % 1152) + (i // 1152)
            else:
                index = i - 1280 if i >= 1280 else None
            samples.append((rows[i], index))
    return samples, rows, groups


@t.no_grad()
def run(model, path, broot, *, prefetch=False, gqa=False):
    for name, h in next(lines('extract16'))['assets'].items():
        require(hashlib.sha256((model / name).read_bytes()).hexdigest() == h, name)
    t.set_num_threads(1)
    t.manual_seed(16417)
    backend.room(6400)
    t.cuda.set_per_process_memory_fraction(0.32)
    pairs, _, before = sample('pairs15.tmp', path)
    newer, training, after = sample('tasks16.tmp', path)
    samples = pairs + newer
    blocks = before + [(lo + len(pairs), hi + len(pairs)) for lo, hi in after]
    setup = next(lines('head16'))
    reference = np.frombuffer(zlib.decompress(base64.b64decode(setup['frozen'])), '<f4')
    ids = np.zeros((len(samples), 128), dtype='int64')
    lengths = []
    for i, ((group, q, y, words), idx) in enumerate(samples):
        if idx is not None:
            require(setup['groups'][idx] == [group, q, y, len(words)], 'logit index')
        ids[i, : len(words)] = words
        lengths.append(len(words))
    # Avoid synchronizing a device scalar for every layer and batch.
    widths = [min(128, (lengths[end - 1] + 7) // 8 * 8) for _, end in blocks]
    lengths = t.tensor(lengths, device='cuda') - 1
    index = t.arange(len(samples), device='cuda')
    reader = backend.Reader(model)
    rotation = backend.rotation(128)
    token = t.tensor(ids, device='cuda')
    x = reader.embed(ids)
    started = sync()
    with LayerReader(reader, prefetch) as layers:
        for j in range(27):
            stats = backend.room(3400)
            w = layers.get(j, lookahead=prefetch and stats[1] > 6400)
            for (i, end), n in zip(blocks, widths):
                x[i:end, :n], _ = backend.block(w, x[i:end, :n], rotation, i == 0, gqa=gqa)
            del w
            t.cuda.current_stream().synchronize()
            print('layer', j, flush=True)
        w = layers.get(27)
    h = backend.head(model, reader)
    tail = x[index, lengths]
    gap = []
    projections = []
    for i, end in blocks:
        qkv = backend.qkv(w, x[i:end], rotation)
        # Retain one query per sequence, not every prompt query.
        projections.append((qkv[0].transpose(1, 2)[index[: end - i], lengths[i:end]], *qkv[1:]))
        y, _ = backend.block(w, x[i:end], rotation, i == 0, projected=qkv, gqa=gqa)
        gap.append(backend.scores(h, y[index[: end - i], lengths[i:end]]))
    q, k, v = [t.cat(parts) for parts in zip(*projections)]
    del projections, qkv, y
    gap = t.cat(gap).float().cpu().numpy()
    summary = {
        'torch': t.__version__,
        'layers': 28,
        'rows': len(x),
        'prefetch': prefetch,
        'prefetched': layers.issued,
        'gqa': gqa,
        'seconds': sync() - started,
        'peak': t.cuda.max_memory_allocated(),
    }
    for name, lo, hi in [('prior', 0, 128), ('fresh', 128, len(samples))]:
        valid = [i for i in range(lo, hi) if samples[i][1] is not None]
        want = reference[[samples[i][1] for i in valid]]
        got = gap[valid]
        require(len(valid) > 0 and np.isfinite(got).all(), name)
        summary[name] = dict(
            n=len(valid),
            exact=int((got == want).sum()),
            max_abs=float(abs(got - want).max()),
            changed_choices=int(((got > 0) != (want > 0)).sum()),
        )
    cnt = np.zeros(152064)
    for row in training[:1024]:
        cnt[np.unique(row[3])] += 1
    rare = t.as_tensor(1 - cnt[ids] / 1024, device='cuda', dtype=t.float32)
    head16.data = dict(q=q, k=k, v=v, ell=lengths)
    head16.prior = rare
    errors = {}
    for mode in ('skew', 'square', 'diff', 'linear', 'sym', 'shift'):
        mod = LastQueryResidual(mode=mode).cuda()
        api = mod.features(q, k, v, lengths, rare)
        ref = head16.pair(index, mod.s, mode)
        errors[mode] = float((api - ref).abs().max())
    summary['feature_error'] = errors
    if broot is not None:
        spec = importlib.util.spec_from_file_location('release_b', broot / 'pcar.py')
        b = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(b)
        for mode in ('v15', 'v15ce', 'energy', 'linear', 'permuted', 'bounded'):
            read = (b.BoundedQwenMargin() if mode == 'bounded' else b.QwenMargin(mode)).cuda()
            z, u = read(q[:128], k[:128], v[:128], lengths[:128], token[:128])
            corrected = read.score(backend.scores(h, backend.finish(w, tail[:128], z)), u)
            require(t.isfinite(corrected).all().item() and corrected.shape == (128,), mode)
        summary['finite_b_readouts'] = 6
    print(json.dumps(summary, allow_nan=False), flush=True)
    require(max(errors.values()) < 1e-4, 'v0.1c feature check')
    for name in ['prior', 'fresh']:
        require(summary[name]['max_abs'] == 0.0, 'frozen gap: ' + name)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument(
        '--inputs', type=Path, default=Path(os.getenv('PCAR_INPUTS', ROOT.parent / 'inputs'))
    )
    p.add_argument('--sibling', type=Path)
    p.add_argument('--prefetch', action='store_true')
    p.add_argument('--gqa', action='store_true')
    a = p.parse_args()
    run(a.model, a.inputs, a.sibling, prefetch=a.prefetch, gqa=a.gqa)
