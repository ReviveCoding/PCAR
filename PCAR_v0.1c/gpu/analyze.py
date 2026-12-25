"""Aggregate CUDA scores and timings with single-threaded OpenBLAS."""

import csv, json, itertools, zlib, base64, os, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import linear_sum_assignment

os.chdir(Path(__file__).resolve().parent)


def read(f):
    return [json.loads(l) for l in Path(f + '.jsonl').read_text().splitlines()]


def write(f, d):
    assert d
    with open(f + '.csv', 'w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=d[0].keys())
        w.writeheader()
        w.writerows(d)


def decode(x):
    z = (
        np.frombuffer(zlib.decompress(base64.b64decode(x)), dtype='<f4')
        .astype(float)
        .reshape(-1, 2)
    )
    assert np.isfinite(z).all()
    return z


_bootstrap_weights = {}


def boot(a, g, n=5000):
    # balanced study design: same number of questions per task
    a = np.array(a)
    s, m = a.shape
    key = (s, n, tuple(g))
    if key not in _bootstrap_weights:
        r = np.random.default_rng(106790)
        w = r.multinomial(s, [1 / s] * s, n) / s
        Q = []
        for k in np.unique(g):
            ii = np.where(g == k)[0]
            t = len(ii)
            Q.append(
                (ii, r.multinomial(t, [1 / t] * t, n).astype(np.uint8 if t <= 255 else np.uint16))
            )
        _bootstrap_weights[key] = w, Q
    w, Q = _bootstrap_weights[key]
    b = np.zeros(n)
    for ii, M in Q:
        b += np.sum((w @ a[:, ii]) * (M / len(ii)), 1) / len(Q)
    v = a.mean(1)
    perm = np.array(list(itertools.product([-1, 1], repeat=s)))
    p = (np.abs(perm @ v) >= abs(v.sum()) - 1.0e-10).mean()
    return dict(
        delta=a.mean(),
        lo=np.quantile(b, 0.025),
        hi=np.quantile(b, 0.975),
        negative=int(sum(v < 0)),
        signflip=p,
    )


def loss(z, y):
    return np.logaddexp(0, z) - z * y


def acc(z, y):
    return 50 + 50 * np.sign(z * (2 * y - 1))


def matched(groups):
    a = read('profile16')
    assert len(a) == 512 and all(
        (r['tag'], r['idx']) == tuple(k[:2]) for r, k in zip(a, groups[::2])
    )
    print(
        'labels',
        [
            (g, sum(r['positive'] for r in a if r['tag'] == g))
            for g in sorted(set(v['tag'] for v in a))
        ],
    )
    result = []
    pairs = []
    for tag in np.unique([r['tag'] for r in a]):
        i, j = [
            np.array([k for k, v in enumerate(a) if v['tag'] == tag and v['positive'] == b])
            for b in [0, 1]
        ]
        x = np.array([[v[c] for c in ['n', 'overlap', 'left', 'right']] for v in a])
        dx = np.abs(x[i, None] - x[j])
        ok = (dx <= [8, 0.08, 12, 12]).all(-1)
        u, v = linear_sum_assignment(np.where(ok, (dx / [8, 0.08, 12, 12]).sum(-1), 10000))
        for l, r in zip(u, v):
            if ok[l, r]:
                neg, pos = i[l], j[r]
                pairs.append([neg, pos])
                result.append(
                    dict(
                        task=tag,
                        negative=neg,
                        positive=pos,
                        tokens=dx[l, r, 0],
                        overlap=dx[l, r, 1],
                        left=dx[l, r, 2],
                        right=dx[l, r, 3],
                    )
                )
    write('matched', result)
    return np.array(pairs)


def qwen(name='head16'):
    a = read(name)
    meta = a[0]
    assert a[-1]['tag'] == 'end'
    plan = meta['plan']
    seed = plan['seeds']
    G = meta['groups']
    g = np.array([v[0].removeprefix('test_') for v in G[::2]])
    y = np.array([v[2] for v in G]).reshape(-1, 2)
    assert (y.sum(1) == 1).all() and len(g) == 1664
    pair = matched(G)
    p0, p1 = pair.T
    data = {(r['arm'], r['seed']): r for r in a if r['tag'] in ('base', 'eval')}
    results = []
    cost = []
    deltas = []
    tracker = []
    for budget in ['fixed', 'time']:
        Z = {'frozen': np.stack([decode(meta['frozen']) for _ in seed])}
        for m in (['V', 'HA2', 'T', 'affine'] if name == 'head16' else ['V']) + plan['arms']:
            records = [data[m, s] for s in seed]
            is_base = records[0]['tag'] == 'base'
            sub = records if is_base else [r['rec'][budget] for r in records]
            Z[m] = np.stack([decode(r['y']) for r in sub])
            sec = np.array([r['sec' if is_base else 'secs'] for r in sub])
            if not is_base:
                assert all(r['npar'] == 7168 for r in records)
                if budget == 'time':
                    assert max(sec) <= plan['cap']
                else:
                    assert all(r['steps'] == plan['steps'] for r in sub)
            cost.append(
                dict(
                    budget=budget,
                    arm=m,
                    steps=np.mean([r.get('steps', 96) for r in sub]),
                    least=min(r.get('steps', 96) for r in sub),
                    most=max(r.get('steps', 96) for r in sub),
                    seconds=sec.mean(),
                    minimum=sec.min(),
                    maximum=sec.max(),
                    with_V=sec.mean()
                    + (0 if is_base else np.mean([data['V', s]['sec'] for s in seed])),
                )
            )
        for m in plan['arms']:
            Z[m + '_125'] = Z['V'] + (Z[m] - Z['V']) * 0.125
        for bucket, subset in [
            ('fresh', np.arange(len(g)) < 512),
            ('prior', np.arange(len(g)) >= 512),
        ] + [(k, g == k) for k in np.unique(g)]:
            gg = g[subset]
            Y = y[None, subset, :]
            v = Z['V'][:, subset]
            avg = Z['V'][:, subset]
            values = {}
            for m, zz in Z.items():
                z = zz[:, subset]
                d = z - v
                odd = (z - z[:, :, ::-1]) * 0.5
                # Group by task, independent queues for each initial order. Round down to meet cap.
                mask = np.zeros_like(z, dtype=bool)
                for k in np.unique(gg):
                    ids = np.where(gg == k)[0]
                    idx = np.argsort(abs(z[:, ids]), axis=1, kind='stable')[:, : len(ids) // 10]
                    np.put_along_axis(mask, ids[idx], True, axis=1)
                route = np.where(mask, odd, z)
                ce = loss(z, Y)
                ac = acc(z, Y)
                ref = acc(v, Y)
                grad = ((expit(v) - Y) * d).mean()
                q = (d * d).mean()
                e = np.square(d.mean(2)).mean()
                dloss = ce.mean() - loss(v, Y).mean()
                assert dloss - grad >= -1e-10
                results.append(
                    dict(
                        budget=budget,
                        set=bucket,
                        arm=m,
                        questions=len(gg),
                        nll=ce.mean(),
                        accuracy=ac.mean(),
                        two_nll=loss(odd, Y).mean(),
                        two_accuracy=acc(odd, Y).mean(),
                        route_nll=loss(route, Y).mean(),
                        route_accuracy=acc(route, Y).mean(),
                        extra=mask.mean(),
                        both=np.mean((ac == 100).all(2)) * 100,
                        improve_pp=np.maximum(ac - ref, 0).mean(),
                        damage_pp=np.maximum(ref - ac, 0).mean(),
                        energy_even=e / q if q else 0,
                        gradient=grad,
                        curvature=dloss - grad,
                        delta=dloss,
                        mean_sq=q,
                        safe=max(-8 * grad / q, 0) if q > 0 else 0,
                    )
                )
                if bucket == 'fresh':
                    x = acc(zz[:, p0], y[p0])
                    r = acc(zz[:, p1], y[p1])
                    sgn = 2 * y - 1
                    tracker.append(
                        dict(
                            budget=budget,
                            arm=m,
                            pairs=len(p0),
                            accuracy=(r + x).mean() / 2,
                            both=100 * ((x == 100) & (r == 100)).mean(),
                            correct_order=100
                            * ((zz[:, p0] * sgn[p0] + zz[:, p1] * sgn[p1]) > 0).mean(),
                        )
                    )
                values[m] = (ce.mean(2), ac.mean(2))
            if bucket in ['fresh', 'prior']:
                for m, other in [
                    ('skew', x)
                    for x in [
                        'frozen',
                        'T',
                        'affine',
                        'V',
                        'HA2',
                        'skew_ce',
                        'v15',
                        'LoRA',
                        'square',
                        'linear',
                        'diff',
                        'sym',
                        'shift',
                    ]
                ] + [('skew_125', x) for x in ['V', 'skew', 'LoRA_125', 'square_125', 'T']]:
                    if m not in values or other not in values:
                        continue
                    for stat, w1, w0 in zip(['nll', 'accuracy'], values[m], values[other]):
                        deltas.append(
                            dict(
                                budget=budget,
                                set=bucket,
                                arm=m,
                                ref=other,
                                metric=stat,
                                **boot(w1 - w0, gg),
                            )
                        )
    write(name + '_scores', results)
    write(name + '_cost', cost)
    write(name + '_delta', deltas)
    write(name + '_pairs', tracker)


def lm(f='lm16'):
    a = read(f)
    p = a[0]['plan']
    assert a[-1]['tag'] == 'end'
    d = {(r['arm'], r['seed']): r for r in a[1:-1]}
    assert len(d) == len(p['seeds']) * len(p['arms']) == len(a) - 2
    out = []
    diff = []
    base = f == 'lm16'

    def runs(m):
        return [d[m, s] for s in p['seeds']]

    if base:
        assert all(len(set(d[m, s]['starts'] for m in p['arms'])) == 1 for s in p['seeds'])
        assert all(r['data']['time']['secs'] <= p['cap'] for r in d.values())
        assert all(r['data']['fixed']['steps'] == p['updates'] for r in d.values())
    for b in ['fixed', 'time'] if base else ['frozen']:
        S = {}
        T = {}
        for m in p['arms']:
            r = runs(m)
            v = [x['data'][b] for x in r] if base else r
            get = lambda k: np.array([x[k] for x in v])
            S[m] = get('y')
            T[m] = get('cut' if base else 'base')
            summary = dict(
                budget=b,
                arm=m,
                nll=S[m].mean(),
                cut=T[m].mean(),
                direct=(S[m] - T[m]).mean(),
                seconds=get('secs').mean(),
                peak_mb=max(x['peak'] for x in r) / 2**20,
            )
            if base:
                assert (m[0] != '0' or '/' not in m) or np.allclose(
                    [x['data']['fixed']['offset'] for x in r],
                    [x['data']['fixed']['y'] for x in r],
                    rtol=1.0e-5,
                )
                summary.update(
                    steps=get('steps').mean(),
                    least=get('steps').min(),
                    most=get('steps').max(),
                    params=r[0]['params'],
                    short=get('short').mean() if b == 'fixed' else '',
                    long=get('long').mean() if b == 'fixed' else '',
                    offset=get('offset').mean() if b == 'fixed' else '',
                    grad_max=max(x['grad'] for x in r),
                    clips=sum(x['clips'] for x in r),
                )
            else:
                assert np.allclose(T[m], np.array([x['y'] for x in runs('none')]))
                summary.update(base_time=get('base_time').mean())
                for k in ['128', '512', '4096']:
                    sample = np.array([x['lat'][k] for x in r])
                    summary['p50_' + k] = np.median(sample)
                    summary['p95_' + k] = np.quantile(sample, 0.95)
            out.append(summary)
        target, none = ('0/center', '0/none') if base else ('center', 'none')
        tests = [(target, m, S[target] - a) for m, a in S.items() if m != target]
        tests += [(target, 'cut', S[target] - T[target]), ('cut', none, T[target] - S[none])]
        if base:
            tests += [('0/v15', m, S['0/v15'] - S[m]) for m in ['.01/v15', '.04/v15', '0/none']]
        for x, y, z in tests:
            diff.append(
                dict(
                    budget=b,
                    arm=x,
                    ref=y,
                    wins_book=(z.mean(0) < 0).sum(),
                    **boot(z, np.zeros(z.shape[1]), 12000),
                )
            )
    write(f + '_scores', out)
    write(f + '_diff', diff)


if __name__ == '__main__':
    for m in sys.argv[1:]:
        if m.startswith(('head', 'guard')):
            qwen(m)
        else:
            lm(m)
