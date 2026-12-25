"""Compare the streaming readout with direct evaluation at selected prefixes."""

import os, json

for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
from pathlib import Path
import numpy as np


def stream(s, h):
    # s = Txd, h = Tx2xv. Supply one completed triplet at each update.
    n, d = s.shape
    v = h.shape[-1]
    S = np.zeros((d, 2, v))
    V = S.copy()
    K = np.zeros(d)
    N = K.copy()
    mu = K.copy()
    eta = np.zeros((2, v))
    for t, (key, val) in enumerate(zip(s, h), 1):
        g = np.exp(-3 * key**2)
        S = g[:, None, None] * S + key[:, None, None] * val
        V = g[:, None, None] * V + val
        K = g * K + key
        N = g * N + 1
        mu += (key - mu) / t
        eta += (val - eta) / t
        yield S - K[:, None, None] * eta - mu[:, None, None] * (V - N[:, None, None] * eta)


if __name__ == '__main__':
    stats = []
    for n in (128, 512, 4096):
        g = np.random.default_rng(17291 + n)
        k = g.normal(size=(n - 3, 24)) * 0.22
        s = np.sign(k) * np.maximum(abs(k) - 0.12, 0)
        h = g.normal(size=(n - 3, 2, 8))
        worst = 0.0
        count = 0
        for t, M in enumerate(stream(s, h), 1):
            if t > 64 and t % 127 and t != len(s):
                continue
            x = s[:t]
            y = h[:t]
            a = 3 * x**2
            d = np.exp(a - np.cumsum(a[::-1], axis=0)[::-1])
            true = ((x - x.mean(0)) * d).T @ (y - y.mean(0)).reshape(t, 16)
            worst = max(worst, float(abs(true.reshape(24, 2, 8) - M).max()))
            count += 1
        assert worst < 1e-10
        stats.append(dict(n=n, checked=count, maxerror=worst))
    print(stats)
    Path(__file__).with_suffix('.json').write_text(json.dumps(stats, indent=2))
