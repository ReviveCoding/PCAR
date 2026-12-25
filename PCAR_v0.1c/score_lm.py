"""Compare paired 25-layer runs with their archived v0.1c checkpoints."""

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != 42 or rows[0]['tag'] != 'setup' or rows[-1]['tag'] != 'end':
        raise ValueError('Require a complete 40-run study')
    conf = rows[0]
    runs = {(r['seed'], r['arm']): r for r in rows[1:-1] if r['tag'] == 'run'}
    if len(runs) != 40 or set(runs) != {
        (s, a) for s in conf['plan']['seeds'] for a in conf['plan']['arms']
    }:
        raise ValueError('Missing, duplicate, or unexpected trial')
    return conf, runs


def compare(filename):
    old, a = read(ROOT / 'gpu' / 'lm16.jsonl')
    new, b = read(filename)
    if any(old[k] != new[k] for k in ('plan', 'hashes')):
        raise ValueError('Plan or input differs')
    err = []
    by_arm = {}
    elapsed = []
    capped = []
    arms = {}
    for k, x in a.items():
        y = b[k]
        if any(x[f] != y[f] for f in ('starts', 'params')):
            raise ValueError(f'Incompatible trial {k}')
        fx, fy = x['data']['fixed'], y['data']['fixed']
        if fx['steps'] != fy['steps'] or fx['steps'] != old['plan']['updates']:
            raise ValueError(f'Step count changed {k}')
        for field in ('y', 'cut', 'short', 'long', 'offset'):
            v, w = [np.array(z[field], dtype=float) for z in (fx, fy)]
            if v.shape != w.shape or v.shape != (6,) or not np.isfinite([v, w]).all():
                raise ValueError(f'Invalid output {k} {field}')
            err.extend(abs(v - w))
            by_arm.setdefault(k[1], []).extend(abs(v - w))
        elapsed.append([fx['secs'], fy['secs']])
        tx, ty = x['data']['time'], y['data']['time']
        if ty['secs'] > new['plan']['cap']:
            raise ValueError('Exceeded time cap')
        capped.append([tx['steps'], ty['steps']])
        arms.setdefault(k[1], []).append(
            [np.mean(fx['y']), np.mean(fy['y']), np.mean(tx['y']), np.mean(ty['y'])]
        )
    return dict(
        device=new['gpu'],
        torch=new['torch'],
        trials=len(a),
        values=len(err),
        equal=int(np.count_nonzero(np.array(err) == 0)),
        max_abs=float(max(err)),
        max_abs_by_arm={k: float(max(v)) for k, v in by_arm.items()},
        fixed_mean_seconds=np.mean(elapsed, axis=0).tolist(),
        capped_mean_steps=np.mean(capped, axis=0).tolist(),
        same_steps=int(sum(x == y for x, y in capped)),
        columns=['old_fixed', 'new_fixed', 'old_time', 'new_time'],
        nll={m: np.mean(records, axis=0).tolist() for m, records in arms.items()},
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('lm16', type=Path)
    out = compare(cli.parse_args().lm16)
    print(json.dumps(out, allow_nan=False))
    raise SystemExit(int(out['max_abs'] > 1e-6))
