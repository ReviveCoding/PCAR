"""Compare a new FLAN run with the published evaluation tables."""

import argparse, csv, json, math
from pathlib import Path


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def compare(archive, run, stem):
    ref = read(archive / (stem + '.csv'))
    obs = read(run / (stem + '.csv'))
    if (archive / (stem + '.csv')).samefile(run / (stem + '.csv')):
        raise ValueError('Replay and archive must be separate')
    keys = {'mc': ['budget', 'method', 'task'], 'open': ['mode', 'seed'], 'squad': ['method']}[stem]
    records = {tuple(r[k] for k in keys): r for r in obs}
    if len(records) != len(obs) or len(obs) != len(ref):
        raise ValueError(f'{stem} row coverage')
    report = {}
    for r in ref:
        key = tuple(r[k] for k in keys)
        row = records.pop(key)
        if row.keys() != r.keys():
            raise ValueError('Columns changed')
        group = report.setdefault(r.get('budget', 'all'), dict(n=0, max_abs={}, steps_changed=0))
        group['n'] += 1
        for c in r:
            if c in keys or c == 'seconds':
                continue
            if r[c] == row[c] == '':
                continue
            e = abs(float(row[c]) - float(r[c]))
            if not math.isfinite(e):
                raise ValueError((key, c))
            if c == 'steps' and e > 0:
                group['steps_changed'] += 1
            group['max_abs'][c] = max(group['max_abs'].get(c, 0.0), e)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    cli.add_argument(
        '--tables', nargs='+', choices=['mc', 'open', 'squad'], default=['mc', 'open', 'squad']
    )
    args = cli.parse_args()
    for study in args.tables:
        required = {
            'mc': 'mc_scores.npz',
            'open': 'nq_scores.jsonl',
            'squad': 'squad_scores.jsonl',
        }[study]
        if (args.run / (study + '.csv')).stat().st_mtime_ns < (
            args.run / required
        ).stat().st_mtime_ns:
            raise ValueError('Regenerate the score table after inference')
    out = {s: compare(Path(__file__).resolve().parent, args.run, s) for s in args.tables}
    print(json.dumps(out, allow_nan=False))
    raise SystemExit(
        int(
            any(
                max(v['max_abs'].values()) > 1e-6
                for study in out.values()
                for name, v in study.items()
                if name != 'time'
            )
        )
    )
