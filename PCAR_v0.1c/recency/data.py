import os

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np, torch as t, torch.nn.functional as F
from pathlib import Path
import time, json, hashlib

t.set_num_threads(1)
root = Path(__file__).resolve().parent


def make(g, N, n, m, kind, paired):
    # The key and value alphabets are disjoint. Only the symbols enter the model.
    y0 = g.integers(0, 8, (N, m))
    y1 = (y0 + g.integers(1, 8, (N, m))) % 8
    keys = g.random((N, 16)).argsort(1)[:, :m]
    q = keys[:, 0]
    slots = np.arange(4, n - 5, 7)
    if kind in ('far', 'copy', 'latest'):
        slots = slots[slots < n // 2 + 4]
    pos = slots[g.random((N, len(slots))).argsort(1)[:, :m]]
    assert pos.shape == (N, m)
    if kind in ('latest', 'order', 'fresh'):
        assert m >= 2
        keys[:, 1] = keys[:, 0]
        pos[:, 0], pos[:, 1] = np.minimum(pos[:, 0], pos[:, 1]), np.maximum(pos[:, 0], pos[:, 1])
        if kind == 'latest':
            y1[:, 0] = (y0[:, 0] + 1) % 8
        if kind != 'fresh':
            y0[:, 1] = y1[:, 0]
            y1[:, 1] = y0[:, 0]
    i = np.arange(N)[:, None]
    x = np.zeros((N, n), dtype=np.int64)
    x[i, pos] = 1 + keys
    x[i, pos - 1] = 17 + y0
    x[i, pos + 1] = 17 + y1
    if kind == 'noise':
        # Sample distractors from the value alphabet.
        r = g.integers(0, 8, (N, n))
        x = np.where((x == 0) & (g.random((N, n)) < 0.05), 17 + r, x)
    j = np.arange(N)
    side = g.integers(2, size=N)
    x[:, -1] = 25 + q + 16 * side
    label = np.where(side, y1[:, 0], y0[:, 0])
    if kind in ('latest', 'order', 'fresh'):
        label = np.where(side, y1[:, 1], y0[:, 1])
    if paired:
        z = x.copy()
        if kind == 'latest':
            for t0 in [0, 1]:
                z[j, pos[:, t0] - 1], z[j, pos[:, t0] + 1] = (
                    x[j, pos[:, t0] + 1],
                    x[j, pos[:, t0] - 1],
                )
            flip = np.where(side, y1[:, 0], y0[:, 0])
        elif kind in ('order', 'fresh'):
            z[j, pos[:, 1] - 1], z[j, pos[:, 1] + 1] = x[j, pos[:, 1] + 1], x[j, pos[:, 1] - 1]
            if kind == 'order':
                z[j, pos[:, 0] - 1], z[j, pos[:, 0] + 1] = x[j, pos[:, 0] + 1], x[j, pos[:, 0] - 1]
            flip = np.where(side, y0[:, 1], y1[:, 1])
        else:
            z[j, pos[:, 0] - 1], z[j, pos[:, 0] + 1] = x[j, pos[:, 0] + 1], x[j, pos[:, 0] - 1]
            flip = np.where(side, y0[:, 0], y1[:, 0])
        assert (label != flip).all()
        x = np.r_[x, z]
        label = np.r_[label, flip]
    return t.from_numpy(x), t.from_numpy(label)
