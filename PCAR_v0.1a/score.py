"""Compare per-window CUDA losses at matching update counts."""

from pathlib import Path
import argparse
import json
import numpy as np
from inputs import EVIDENCE


def compare(path):
    data = [json.loads(line) for line in Path(path).read_bytes().splitlines()]
    if not data or data[-1] != {'complete': True}:
        raise ValueError('An incomplete run cannot be scored')
    meta = data[0]
    for k, h in EVIDENCE['book_sha256'].items():
        if meta['inputs']['books'][k]['historical'] != h:
            raise ValueError(f'Input mismatch for {k}')
    expected = {(s, x['seed']): x for s, d in EVIDENCE['suites'].items() for x in d['trials']}
    runs = {(r['suite'], r['seed']): r['results'] for r in data[1:-1]}
    if len(runs) != len(data) - 2 or set(runs) != set(expected):
        raise ValueError('Both suites and all 12 unique trial records are required')
    rows = {}
    for (suite, seed), trial in expected.items():
        cfg = EVIDENCE['suites'][suite]['config']
        stages = runs[suite, seed]
        if stages.keys() != trial['stages'].keys():
            raise ValueError('Missing stage')
        for label, old in trial['stages'].items():
            new = stages[label]
            y = np.asarray(new['scores'])
            target = np.array([old['scores'][str(i)] for i in cfg['books']])
            if y.shape != target.shape or new['step'] != old['step'] or not np.isfinite(y).all():
                raise ValueError(f'Invalid checkpoint {suite} {seed} {label}')
            rows.setdefault(suite + '/' + label, []).append([target, y])
    result = {}
    for k, records in rows.items():
        ref, actual = np.asarray(records).transpose(1, 0, 2, 3)
        diff = abs(ref - actual)
        result[k] = dict(
            reference=ref.mean(),
            actual=actual.mean(),
            max_abs=diff.max(),
            windows=diff.size,
            within_1e_minus_6=int((diff <= 1e-6).sum()),
        )
    return dict(torch=meta['torch'], numpy=meta['numpy'], device=meta['device'], compare=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    results = compare(cli.parse_args().path)
    print(json.dumps(results, allow_nan=False))
    raise SystemExit(int(any(r['max_abs'] > 1e-6 for r in results['compare'].values())))
