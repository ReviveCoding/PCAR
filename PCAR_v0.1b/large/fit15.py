"""Fit readouts and score each candidate through the final Qwen block."""

import os, sys, time, json, hashlib, base64, zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch as t
import torch.nn.functional as F
from safetensors.torch import load_file
from extract import Reader, head, finish, scores, sha, sync, room
from kernel import make, std, gain, projection, base, weights, rel
from paths import Path as Earlier


def enc(b):
    return base64.b64encode(zlib.compress(b, 9)).decode()


def arr(a, ty='<f4'):
    z = a.detach().cpu().double().numpy()
    x = z.astype(ty)
    assert np.isfinite(x).all()
    if ty == '<f2':
        assert np.array_equal(z, x.astype('f8'))
    return enc(x.tobytes())


def log(**r):
    with output.open('a') as g:
        g.write(json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n')
    print(r['tag'], r.get('seed', ''), r.get('seconds', ''), flush=True)


def setup(d):
    global P, w, h, data, rows, n, nb, fit, dev, test, Y, omega, front, tail, prior
    P = json.loads(Path('plan715.json').read_text())
    t.set_num_threads(1)
    room(8500)
    t.cuda.set_per_process_memory_fraction(0.53)
    w = Reader(d).layer(27)
    h = head(d)
    cache = Path('../inputs')
    rows = []
    data = {}
    sets = []
    for j, f in enumerate((cache, Path('.'), cache)):
        records, meta = json.loads((f / ('pairs15.tmp' if j == 1 else 'tokens12.tmp')).read_text())
        assert sha(json.dumps(records).encode()) == meta['input']
        idx = [
            a
            for a, r in enumerate(records)
            if j == 1 or r[0].split('_')[0] in (('fit', 'dev') if j == 0 else ('wino', 'bcopa'))
        ]
        idx = sorted(idx, key=lambda a: records[a][0].startswith('dev'))
        rows.extend(records[a] for a in idx)
        u = load_file(str(f / 'features12.safetensors'), device='cpu')
        t_idx = t.tensor(idx)
        assert t.equal(u['ell'][t_idx], t.tensor([len(records[i][-1]) - 1 for i in idx]))
        sets.append({k: v.index_select(0, t_idx).to('cuda') for k, v in u.items()})
        del u
    data = {k: t.cat([s[k] for s in sets]) for k in sets[0]}
    nb = 1664
    n = len(rows)
    fit = t.arange(nb, device='cuda')
    dev = t.arange(nb, 2016, device='cuda')
    test = t.arange(2016, n, device='cuda')
    assert (
        n == 5860
        and all(r[0].startswith('fit') for r in rows[:nb])
        and all(r[0].startswith('dev') for r in rows[nb:2016])
    )
    for a, b in zip(rows[:2016:2], rows[1:2016:2]):
        assert a[:2] == b[:2]
    for a, b in zip(rows[4320::2], rows[4321::2]):
        assert a[:2] == b[:2] and a[2] + b[2] == 1
    for a, b in zip(rows[2016:3168], rows[3168:4320]):
        assert a[0] + '_swap' == b[0] and a[1] == b[1] and a[2] + b[2] == 1
    assert not {tuple(r[-1]) for r in rows[:2016]} & {tuple(r[-1]) for r in rows[2016:]}
    Y = t.tensor([r[2] for r in rows], device='cuda', dtype=t.float32)
    # Token rarity uses document frequencies from the training split.
    cnt = np.zeros(152064, dtype=np.int64)
    ids = np.zeros((n, 128), dtype=np.int64)
    for i, row in enumerate(rows):
        if i < nb:
            cnt[np.unique(row[3])] += 1
        ids[i, : len(row[3])] = row[3]
    prior = t.as_tensor(1 - cnt / nb, device='cuda', dtype=t.float32)
    omega = prior[t.as_tensor(ids, device='cuda')]

    def common(seq):
        return next(j for j, a in enumerate(zip(*seq)) if len(set(a)) > 1)

    front = common([r[-1] for r in rows])
    tail = common([r[-1][::-1] for r in rows])


def inputs(b):
    return [data[k][b] for k in ['q', 'k', 'v', 'ell']]


def gap(i, z):
    return scores(h, finish(w, data['x'][i], z.bfloat16()))


def getbase(b):
    q, k, v, e = inputs(b)
    return base(q, k, v, e)[0].flatten(1)
