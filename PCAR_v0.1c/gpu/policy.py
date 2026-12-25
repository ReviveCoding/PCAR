"""Bootstrap the two-pass policy across seeds and questions within each task."""

from analyze import *


def policy(name):
    a = read(name)
    m = a[0]
    A = m['plan']['arms']
    S = m['plan']['seeds']
    D = {(x['arm'], x['seed']): x for x in a if x['tag'] in ('base', 'eval')}
    rows = m['groups'][:1024]
    Y = np.array([r[2] for r in rows]).reshape(1, -1, 2)
    sets = np.array([r[0] for r in rows[::2]])
    prof = read('profile16')
    rng = np.random.default_rng(3451)
    N = 8000
    sc = rng.multinomial(4, [0.25] * 4, N) / 4
    # Same questions resampled across all four seeds and methods. Reuse indices across budgets.
    V = np.zeros((N, 512))
    for k in np.unique(sets):
        i = np.where(sets == k)[0]
        assert len(i) == 128
        V[:, i] = rng.multinomial(128, [1 / 128] * 128, N) / 512
    out = []
    components = []
    for b in ['fixed', 'time']:
        Z = {'frozen': np.stack([decode(m['frozen'])[:512] for _ in S])}
        for arm in ['V', 'T', 'affine', 'HA2'] + A:
            if (arm, S[0]) not in D:
                continue
            Z[arm] = np.stack(
                [
                    decode((d['rec'][b] if 'rec' in d else d)['y'])[:512]
                    for d in (D[arm, s] for s in S)
                ]
            )
        pred = {}
        for arm, z in Z.items():
            odd = (z - z[:, :, ::-1]) * 0.5
            route = z.copy()
            for k in np.unique(sets):
                ids = np.where(sets == k)[0]
                rank = np.argsort(np.abs(z[:, ids]), 1, kind='stable')[:, :12]
                np.put_along_axis(
                    route, ids[rank], np.take_along_axis(odd, ids[rank], axis=1), axis=1
                )
            d = z - Z['V']
            e = d.mean(-1, keepdims=True)
            for key, x in [
                ('single', z),
                ('route', route),
                ('both', odd),
                ('odd_only', z - e),
                ('even_only', Z['V'] + e),
            ]:
                pred[(arm, key)] = [v.mean(2) for v in (loss(x, Y), acc(x, Y))]

        def ci(a):
            vals = ((V @ a.T) * sc).sum(1)
            return dict(
                delta=a.mean(),
                lo=np.quantile(vals, 0.025),
                hi=np.quantile(vals, 0.975),
                by_seed='|'.join(str(round(t, 7)) for t in a.mean(1)),
            )

        for z in ['skew', 'skew_mixed', 'skew_gain']:
            if z not in Z:
                continue
            for x, y, q in [
                ('route', 'single', z),
                ('odd_only', 'single', 'V'),
                ('even_only', 'single', 'V'),
            ] + [
                (k, k, r)
                for r in [
                    'V',
                    'T',
                    'LoRA',
                    'square',
                    'linear',
                    'linear_mixed',
                    'square_mixed',
                    'square_gain',
                ]
                for k in ['route', 'both', 'single']
            ]:
                if (q, y) not in pred:
                    continue
                for metric, l, r in zip(['NLL', 'Acc'], pred[z, x], pred[q, y]):
                    out.append(
                        dict(budget=b, arm=z, mode=x, ref=q, refmode=y, metric=metric, **ci(l - r))
                    )
    write(name + '_policy', out)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        policy(n)
