"""Fit multiple-choice readouts on frozen FLAN logits in two option orders."""

import os

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import torch as t, numpy as np, time, json, hashlib, math
import torch.nn.functional as F
from pathlib import Path

t.set_num_threads(1)
arms = ['single', 'linear', 'prod', 'dyn', 'square', 'roll', 'diff', 'mix', 'unguarded']
seeds = [16439, 16441, 16447, 16451, 16453, 16457]
epochs = 96
CAP = 0.195


def load():
    global \
        score, \
        Q, \
        O, \
        y, \
        M, \
        V, \
        A, \
        B, \
        base, \
        info, \
        K, \
        train, \
        dev, \
        test, \
        mask, \
        sel, \
        weight, \
        globalC, \
        prior, \
        dm
    d = np.load('vectors.npz')
    info = json.loads(Path('items.json').read_text())['rows']
    task, _, split, k, ans, _, seen = zip(*info)
    assert len(set(seen)) == len(seen)
    train, dev, test = [
        t.tensor(np.flatnonzero(np.array(split) == s)) for s in ['train', 'dev', 'test']
    ]
    assert len(train) == 224 and len(dev) == 64 and len(test) == 336
    score = t.tensor(d['score'], dtype=t.float32)
    y = t.tensor(ans)
    X = t.tensor(d['features'], dtype=t.float32)
    K = t.tensor(k)
    mask = t.arange(8)[None, None, :] < K[:, None, None]
    A = t.tensor([int(a.startswith('OBQA')) for a in task])
    Q = X[:, :, :1]
    O = X[:, :, 1:]
    assert t.all(t.isfinite(X))
    M = (O * mask[:, :, :, None]).sum(2, keepdim=True) / K[:, None, None, None]
    V = O - M
    prior = score.masked_fill(~mask, -1e9).softmax(-1)
    B = t.einsum('bvn,bvnd->bvd', prior, O)[:, :, None]
    dm = mask[:, :, :, None].float()
    # Shared temperature only, fitted once to training examples.
    alphas = t.linspace(0.2, 3.0, 113)
    c = min(
        (float(cost(score[train] * a, y[train], mask[train]).mean()), float(a)) for a in alphas
    )[1]
    globalC = c
    base = score * c
    return c


def cost(z, y, m):
    return (
        -z.masked_fill(~m, -1e9)
        .log_softmax(-1)
        .gather(-1, y[:, None, None].expand(-1, 2, 1))
        .squeeze(-1)
    )


def centered(x, j):
    return (x - (x * dm[j]).sum(2, keepdim=True) / K[j, None, None, None]) * dm[j]


def rms(x):
    return F.normalize(x, dim=-1) * math.sqrt(x.shape[-1])


def phi(mode, j):
    a = rms(Q[j] - M[j])
    b = rms(V[j])
    if mode == 'linear':
        p = b
    elif mode == 'single':
        p = O[j]
    elif mode == 'prod':
        p = a * b
    else:
        a1 = rms(Q[j] - B[j])
        b1 = rms(O[j] - B[j])
        g = t.sigmoid(a)

        def combine(u, v):
            if mode == 'roll':
                v = v.roll(37, -1)
            if mode == 'diff':
                return (u * u - v * v) / 2
            s = (u + v).square()
            d = (u - v).square()
            return (s + d if mode == 'square' else s - d) / 4

        p = t.lerp(combine(a, b), combine(a1, b1), g)
    p = centered(p, j)
    return F.normalize(p, dim=-1)


def objective(mode, j, X, H):
    logits = (X @ H[0].tanh()) if mode != 'mix' else X[0] @ H[0].tanh() + X[1] @ H[1].tanh()
    z = base[j] + logits
    losses = cost(z, y[j], mask[j]).mean(1)
    loss = losses.mean()
    if mode != 'unguarded':
        rel = losses - cost(base[j], y[j], mask[j]).mean(1).detach()
        risk = (
            t.stack([(rel * (A[j] == m)).sum() / (A[j] == m).sum().clamp_min(1) for m in (0, 1)])
            .max()
            .relu()
        )
        loss = (
            loss
            + 0.4 * risk
            + 0.125 * ((logits[:, 0] - logits[:, 1]).square().sum(1) / K[j]).mean()
        )
    return loss


def feature(mode, j):
    return (phi('linear', j), phi('dyn', j)) if mode == 'mix' else phi(mode, j)


def eval_features(mode, chunk=32):
    # The normalization and option reductions act within each example. Chunk
    # their scratch space, then keep the original full projection shape.
    def build(arm):
        x = O.new_empty(O.shape)
        for first in range(0, len(y), chunk):
            rows = slice(first, first + chunk)
            x[rows] = phi(arm, rows)
        return x

    return (build('linear'), build('dyn')) if mode == 'mix' else build(mode)


def evaluate(mode, h, X=None):
    with t.no_grad():
        if X is None:
            X = eval_features(mode)
        shift = (X @ h[0].tanh()) if mode != 'mix' else X[0] @ h[0].tanh() + X[1] @ h[1].tanh()
        dev_base, dev_y, dev_mask = base[dev], y[dev], mask[dev]
        baseline = cost(dev_base, dev_y, dev_mask)
        dev_shift, groups = shift[dev], A[dev]

        def regret(a):
            d = cost(dev_base + a * dev_shift, dev_y, dev_mask) - baseline
            return max(float(d[groups == i].mean()) for i in (0, 1)), a

        gain, alpha = min(regret(a) for a in [0.0, 0.125, 0.25, 0.5, 1.0])
    return shift.numpy(), alpha, gain


def fit(mode, seed):
    t.manual_seed(seed)
    a = train[A[train] == 0]
    b = train[A[train] == 1]
    ids = t.cat([s[t.randint(len(s), (3000, 12))] for s in (a, b)], 1)
    h = t.zeros((2 if mode == 'mix' else 1, 768), requires_grad=True)
    opt = t.optim.AdamW([h], lr=0.035, weight_decay=0.01)
    # Start the timer after framework and optimizer initialization.
    snapshots = {}
    elapsed = 0
    last = h.detach().clone()
    lastsec = 0.0
    for i, j in enumerate(ids):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        X = feature(mode, j)
        loss = objective(mode, j, X, h)
        loss.backward()
        opt.step()
        elapsed += time.perf_counter() - t0
        if i + 1 == epochs:
            snapshots['fixed'] = (i + 1, h.detach().clone(), elapsed)
        if elapsed <= CAP:
            last = h.detach().clone()
            lastsec = elapsed
        elif 'time' not in snapshots:
            snapshots['time'] = (i, last, lastsec)
        if len(snapshots) == 2:
            break
    assert len(snapshots) == 2
    return snapshots


def evaluate_snapshots(fitted):
    # Features depend on the frozen input and arm only. Build one full set per
    # arm outside the timed fit, retaining only its small shifts across arms.
    by_mode = {}
    for i, (mode, seed, budget, steps, h, sec) in enumerate(fitted):
        by_mode.setdefault(mode, []).append((i, h))
    results = [None] * len(fitted)
    for mode, pending in by_mode.items():
        X = eval_features(mode)
        for i, h in pending:
            results[i] = evaluate(mode, h, X)
        del X
    return results


def main():
    c = load()
    print('temp', c, flush=True)
    j = train[:4]
    for m in arms:
        feature(m, j)
    fit('single', 100)
    scores = {
        'base': base.numpy(),
        'raw': score.numpy(),
        'y': y.numpy(),
        'mask': mask.numpy(),
        'test': test.numpy(),
    }
    records = []
    fitted = []
    for s in seeds:
        for m in np.random.default_rng(s).permutation(arms):
            snap = fit(str(m), s)
            for budget, (steps, h, sec) in snap.items():
                fitted.append((str(m), s, budget, steps, h, sec))
            print(s, m, steps, round(sec, 4), flush=True)
    for (m, s, budget, steps, h, sec), (shift, alpha, gain) in zip(
        fitted, evaluate_snapshots(fitted)
    ):
        tag = f'{m}_{budget}_{s}'
        scores[tag] = shift
        scores[tag + '_coef'] = h.numpy()
        records.append(
            dict(
                mode=m,
                budget=budget,
                seed=s,
                steps=steps,
                sec=sec,
                alpha=alpha,
                gain=gain,
                numel=h.numel(),
            )
        )
    np.savez_compressed('mc_scores.npz', **scores)
    Path('mcfit.json').write_text(
        json.dumps(
            dict(c=c, arms=arms, seeds=seeds, wall=CAP, steps=epochs, records=records), indent=1
        )
    )


if __name__ == '__main__':
    main()
