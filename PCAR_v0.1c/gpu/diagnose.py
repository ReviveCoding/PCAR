"""Measure sensitivity to option order, interpolation and decision reversals."""

from analyze import *
from scipy.optimize import minimize_scalar


def diagnostics(name):
    a = read(name)
    base = a[0]
    seeds = base['plan']['seeds']
    data = {(x['arm'], x['seed']): x for x in a if x['tag'] in ['base', 'eval']}
    y = np.array([v[2] for v in base['groups']]).reshape(-1, 2)
    g = np.array([v[0].removeprefix('test_') for v in base['groups'][::2]])
    out = []
    lat = []
    if name == 'guard16':
        for m in ['V'] + base['plan']['arms']:
            x = np.array([data[m, s]['lat'] for s in seeds])
            lat.append(
                dict(
                    arm=m,
                    median_ms=np.median(x),
                    p95_ms=np.quantile(x, 0.95),
                    low_seed=np.median(x, 1).min(),
                    high_seed=np.median(x, 1).max(),
                )
            )
        write(name + '_latency', lat)
    for b in ['fixed', 'time']:
        v = np.stack([decode(data['V', s]['y']) for s in seeds])
        for m in base['plan']['arms']:
            z = np.stack([decode(data[m, s]['rec'][b]['y']) for s in seeds])
            if m.endswith('gain'):
                assert np.all(acc(z, y) == acc(v, y))
            for label, idx in [('fresh', slice(0, 512)), ('prior', slice(512, None))]:
                val = v[:, idx]
                Y = y[None, idx]
                d = (z - v)[:, idx]
                d1 = (d + d[:, :, ::-1]) * 0.5
                d2 = d - d1
                assert abs(np.mean(d1 * d2)) < 1.0e-10
                f = lambda u: loss(val + u, Y).mean()
                j = lambda u: acc(val + u, Y).mean()
                f0 = f(0)
                f1 = f(d1)
                f2 = f(d2)
                ft = f(d)
                j0 = j(0)
                j1 = j(d1)
                j2 = j(d2)
                jt = j(d)
                r = minimize_scalar(lambda s: f(d * s), bounds=(0, 1), method='bounded')
                one_loss, one_step = min([(r.fun, r.x), (f0, 0), (ft, 1)])
                deltas = (expit(val) - Y) * d
                cf = (np.abs(val) <= np.abs(d)).mean()
                out.append(
                    dict(
                        budget=b,
                        group=label,
                        arm=m,
                        even=(d1 * d1).mean() / (d * d).mean(),
                        sd=np.sqrt((d * d).mean()),
                        even_grad=((expit(val) - Y) * d1).mean(),
                        odd_grad=((expit(val) - Y) * d2).mean(),
                        even_only_nll=f1 - f0,
                        odd_only_nll=f2 - f0,
                        shap_even=0.5 * (f1 - f0 + ft - f2),
                        shap_odd=0.5 * (f2 - f0 + ft - f1),
                        even_only_acc=j1 - j0,
                        odd_only_acc=j2 - j0,
                        shap_acc_even=0.5 * (j1 - j0 + jt - j2),
                        shap_acc_odd=0.5 * (j2 - j0 + jt - j1),
                        crossable=100 * cf,
                        oracle_scale=one_step,
                        oracle_nll=one_loss,
                        oracle_acc=j(one_step * d),
                    )
                )
    write(name + '_diagnostics', out)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        diagnostics(name)
