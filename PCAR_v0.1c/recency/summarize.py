import csv, json, itertools, hashlib, os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

R = Path(__file__).resolve().parent


def dump(name, rows):
    with (R / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def get(tag):
    plan = json.loads((R / ('plan.json' if tag == 'results' else 'confirm_plan.json')).read_text())
    for fn, sha in (plan['hashes'] if tag == 'results' else {'confirm.py': plan['sha']}).items():
        assert hashlib.sha256((R / fn).read_bytes()).hexdigest() == sha
    raw = [json.loads(row) for row in (R / (tag + '.jsonl')).read_text().splitlines()]
    d = {(t['seed'], t['mode']): t for t in raw}
    ns = len(plan['seeds'])
    assert len(d) == len(raw) == len(plan['modes']) * ns
    summary = []
    cut = []
    e = []
    train = []
    x = {}
    for k, r in d.items():
        assert r['params'] == 4560
        train.append(
            dict(
                seed=k[0],
                mode=k[1],
                cpu=r['cpu'],
                loss=r['loss'],
                **{
                    key + '_' + field: value
                    for key, v in r['gate'].items()
                    for field, value in v.items()
                },
            )
        )
    for j, u in enumerate(raw[0]['rows']):
        n = u['n']
        task = u['kind']
        y = u['y']
        N = len(y) // 2
        assert np.all(np.array(y[:N]) != y[N:])
        for m in plan['modes']:
            rows = [d[s, m]['rows'][j] for s in plan['seeds']]
            assert all(r['n'] == n and r['kind'] == task and r['y'] == y for r in rows)
            p = np.asarray([r['p'] for r in rows])
            c = (p == y).reshape(ns, 2, N)
            acc = c.mean((1, 2))
            x[m, n, task] = c.mean(1)
            assert np.array_equal(acc, [r['acc'] for r in rows])
            assert np.array_equal(c.all(1).mean(1), [r['both'] for r in rows])
            summary.append(
                dict(
                    n=n,
                    task=task,
                    mode=m,
                    pairs=N,
                    acc=acc.mean(),
                    minimum=acc.min(),
                    maximum=acc.max(),
                    both=c.all(1).mean(),
                    switched=(p[:, :N] != p[:, N:]).mean(),
                    nll=np.mean([r['nll'] for r in rows]),
                )
            )
            if 'cut' in rows[0]:
                lost = np.mean([r['cut'] for r in rows])
                cut.append(
                    dict(n=n, task=task, acc=acc.mean(), disabled=lost, loss=acc.mean() - lost)
                )
            e.append(
                dict(
                    n=n,
                    task=task,
                    mode=m,
                    checked=ns * 4,
                    maxerror=max(r['compression_error'] for r in rows),
                    mismatch=sum(r['compression_argdiff'] for r in rows),
                )
            )
    dump(tag + '_summary', summary)
    dump(tag + '_cut', cut)
    dump(tag + '_compression', e)
    dump(tag + '_training', train)
    print(
        tag,
        'max_abs_error',
        max(r['maxerror'] for r in e),
        'argdiff',
        sum(q['mismatch'] for q in e),
        '/',
        sum(q['checked'] for q in e),
    )
    for u in raw[0]['rows']:
        if u['n'] == 4096:
            print(
                u['kind'],
                ' '.join(
                    '%s %.3f' % (m, 100 * x[m, 4096, u['kind']].mean()) for m in plan['modes']
                ),
            )
    return plan, x


def contrast(plan, x):
    g = np.random.default_rng(713)
    n = len(plan['seeds'])
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    rows = []
    for m in plan['modes']:
        if m == 'center':
            continue
        a = np.stack([x['center', j, 'chain'] - x[m, j, 'chain'] for j in [512, 4096]], 1)
        v = a.mean((1, 2))
        p = (np.abs(signs @ v) >= abs(v.sum()) - 1e-13).mean()
        w = g.multinomial(n, np.ones(n) / n, 5000) / n
        z = np.zeros(len(w))
        for i, b in enumerate(a.transpose(1, 0, 2)):
            idx = g.integers(b.shape[-1], size=(len(w), b.shape[-1]))
            z += np.take_along_axis(w @ b, idx, axis=1).mean(1) / 2
        lo, hi = np.percentile(z, [2.5, 97.5])
        average = lambda key: np.mean([x[key, j, 'chain'].mean() for j in (512, 4096)])
        rows.append(
            dict(
                vs=m,
                center=average('center'),
                control=average(m),
                delta=v.mean(),
                seed_wins=int((v > 0).sum()),
                sign_p=p,
                low=lo,
                high=hi,
            )
        )
    bound = 0
    for j, q in enumerate(sorted(rows, key=lambda r: r['sign_p'])):
        bound = max(bound, min(1, q['sign_p'] * (len(rows) - j)))
        q['holm'] = bound
        print(q)
    dump('confirm_contrasts', rows)


if __name__ == '__main__':
    get('results')
    if (R / 'confirm.jsonl').exists() and len((R / 'confirm.jsonl').read_text().splitlines()) == 32:
        contrast(*get('confirm'))
