import json, os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np, sys, pandas as pd
from pathlib import Path
from scipy.special import logsumexp, softmax


def boot(D, group, seed=167001, B=6000, *, draws=None):
    # ns x n x metrics, equal dataset weights, paired item and independent initialization resampling
    ns, n, nm = D.shape
    if np.all(D == D[0]):
        D = D[:1]
        ns = 1
    # Reuse the same paired resamples across comparisons within a study, never
    # the observations or their scores. Keep integer counts until each block.
    groups, counts = np.unique(group, return_counts=True)
    key = (seed, ns, B, tuple(counts))
    cached = draws.get(key) if draws is not None else None
    if cached is None:
        rng = np.random.default_rng(seed)
        sw = rng.multinomial(ns, np.ones(ns) / ns, B) / ns
        batches = []
    else:
        sw, batches = cached
    w = np.zeros((B, nm))
    index = 0
    for g in groups:
        x = D[:, group == g]
        L = x.shape[1]
        probabilities = np.ones(L) / L
        for k in range(0, B, 300):
            if cached is None:
                draw = rng.multinomial(L, probabilities, min(B - k, 300))
                if draws is not None:
                    batches.append(draw.astype(np.min_scalar_type(L)))
            else:
                draw = batches[index]
            index += 1
            iw = draw / L
            w[k : k + 300] += np.einsum('bs,bn,snm->bm', sw[k : k + 300], iw, x, optimize=True)
    if draws is not None and cached is None:
        draws[key] = sw, batches
    return np.quantile(w / len(groups), [0.025, 0.975], axis=0)


def pack(out, arm, ref, metrics, arr, budget='', setting='', draws=None):
    D = arr[arm] - arr[ref]
    g = np.arange(D.shape[1]) // 112 if setting == 'mc' else np.zeros(D.shape[1])
    I = boot(D, g, draws=draws)
    d = D.mean((0, 1))
    for j, m in enumerate(metrics):
        out.append([budget, arm, ref, m, d[j], *I[:, j]])


def write(name, rows, cols):
    pd.DataFrame(rows, columns=cols.split()).to_csv(name + '.csv', index=False)


def mc():
    info = json.loads(Path('items.json').read_text())
    rows = info['rows']
    r = json.loads(Path('mcfit.json').read_text())
    d = np.load('mc_scores.npz')
    q = d['test']
    assert len(q) == 336
    y = d['y'][q]
    mask = d['mask'][q]
    tasks = np.array([rows[i][0] for i in q])
    assert all(np.unique(tasks[i : i + 112]).size == 1 for i in [0, 112, 224])
    X = np.load('vectors.npz')
    assert np.array_equal(X['score'], d['raw'])
    assert np.max(abs(d['raw'] * r['c'] - d['base'])) < 1e-5
    met = [
        'original_acc',
        'single_acc',
        'single_nll',
        'both_acc',
        'same_choice',
        'pooled_acc',
        'pooled_nll',
    ]
    out = []
    pairs = []
    draws = {}

    def measures(a):
        z = np.where(mask, a, -1.0e8).astype('d')
        target = np.broadcast_to(y[None, :, None, None], (*z.shape[:-1], 1))
        loss = logsumexp(z, -1) - np.take_along_axis(z, target, -1)[..., 0]
        p = z.argmax(-1)
        c = p == y[None, :, None]
        u = z.mean(2)
        pooled = logsumexp(u, -1) - np.take_along_axis(u, target[:, :, 0], -1)[..., 0]
        return np.stack(
            [
                100 * c[:, :, 0],
                100 * c.mean(2),
                loss.mean(2),
                100 * c.all(2),
                100 * (p[:, :, 0] == p[:, :, 1]),
                100 * (u.argmax(-1) == y),
                pooled,
            ],
            -1,
        )

    for budget in ['fixed', 'time']:
        a = {}
        events = {}
        dec = {}
        for m in ['raw', 'base', *r['arms']]:
            if m not in r['arms']:
                dec[m] = np.stack([d[m][q]] * 6)
                a[m] = measures(dec[m])
                continue
            parts = [x for x in r['records'] if x['mode'] == m and x['budget'] == budget]
            assert [p['seed'] for p in parts] == r['seeds']
            events[m] = parts
            D = np.stack([d[f"{m}_{budget}_{v['seed']}"][q] for v in parts])
            H = np.array([p['alpha'] for p in parts])[:, None, None, None]
            assert (
                np.array(
                    [
                        p['steps'] == 96 if budget == 'fixed' else p['sec'] <= r['wall']
                        for p in parts
                    ]
                )
            ).all()
            dec[m] = d['base'][q] + D
            dec[m + '_dev'] = d['base'][q] + D * H
            a[m] = measures(dec[m])
            a[m + '_dev'] = measures(dec[m + '_dev'])
        for m, x in a.items():
            e = events.get(m.removesuffix('_dev'), [])
            for task in ['macro', *np.unique(tasks)]:
                mask0 = np.ones(len(q), dtype=bool) if task == 'macro' else tasks == task
                out.append(
                    [
                        budget,
                        m,
                        task,
                        mask0.sum(),
                        *(x[:, mask0, :].mean((0, 1))),
                        *[
                            np.mean([z[n] for z in e]) if e else 0
                            for n in ['steps', 'sec', 'alpha', 'numel']
                        ],
                    ]
                )
        for m in ['dyn', 'dyn_dev', 'prod', 'unguarded']:
            for ref in [
                'base',
                'raw',
                'single',
                'linear',
                'square',
                'diff',
                'roll',
                'mix',
                'prod',
                'unguarded',
            ]:
                if m.endswith('_dev') and ref not in ['base', 'raw']:
                    ref += '_dev'
                if m != ref:
                    pack(pairs, m, ref, met, a, budget, 'mc', draws)
        seq = a['dyn'][:, :, 1] - a['base'][:, :, 1]
        crossing = []
        for h in ['dyn', 'dyn_dev', 'square', 'base']:
            for task in np.unique(tasks):

                def good(k):
                    return np.where(mask, dec[k], -1e8).argmax(-1) == y[None, :, None]

                z = (good(h).astype(int) - good('base').astype(int))[:, tasks == task, :]
                crossing.append([h, task, int(z.clip(min=0).sum()), int((-z).clip(min=0).sum())])
        write('crossing_' + budget, crossing, 'mode task fixes harms')
    write('mc', out, 'budget method task n ' + ' '.join(met) + ' steps seconds dev_weight params')
    write('mc_delta', pairs, 'budget method reference metric diff low high')


def gen():
    r = json.loads(Path('nq.json').read_text())
    x = [
        j
        for line in Path('nq_scores.jsonl').read_text().splitlines()
        for j in json.loads(line)['rows']
    ]
    assert [j[0] for j in x] == r['test_ids'] and len(x) == 160
    a = {}
    rows = []
    pairs = []
    draws = {}
    for m in ['frozen', 'cross', 'square', 'linear']:
        ix = [i for i, (k, s) in enumerate(r['arms']) if k == m]
        mat = []
        for i in ix:
            mat.append(
                [
                    [v[i][0] * 100, v[i][1] * 100, 100.0 * (v[i][2] != v[0][2]), v[i][3]]
                    for key, v in x
                ]
            )
        a[m] = np.array(mat)
        for i, h in enumerate(mat):
            rows.append([m, r['arms'][ix[i]][1], *np.mean(h, 0)])
        rows.append([m, 'mean', *np.mean(mat, (0, 1))])
    for ref in ['frozen', 'linear', 'square']:
        pack(pairs, 'cross', ref, ['EM', 'F1', 'changed', 'tokens'], a, setting='NQ', draws=draws)
    write('open', rows, 'mode seed EM F1 changed_sequence_pct length')
    write('open_delta', pairs, 'budget method reference metric diff low high')


if __name__ == '__main__':
    if 'mc' in sys.argv:
        mc()
    if 'gen' in sys.argv:
        gen()
