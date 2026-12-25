"""Run a PCAR v0.1c experiment in a new output directory."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import argparse
import csv
import math
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from pcar_common.experiment import worker_env

root = Path(__file__).resolve().parent
src = root / 'gpu'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('experiment', choices=['lm', 'freeze', 'qwen', 'scores', 'recency'])
parser.add_argument('target', type=Path)
parser.add_argument(
    '--inputs', type=Path, default=Path(os.getenv('PCAR_INPUTS', root.parent / 'inputs'))
)
parser.add_argument('--model', type=Path)
parser.add_argument('--b-run', type=Path, help='Target of the PCAR v0.1b extract or qwen run.')
parser.add_argument(
    '--deterministic',
    action='store_true',
    help='Use deterministic GPU algorithms for a new lm or freeze run.',
)
parser.add_argument(
    '--isolated', action='store_true', help='Launch separate processes for scores and recency'
)
args = parser.parse_args()
if args.deterministic and args.experiment not in ('lm', 'freeze'):
    parser.error('--deterministic requires lm or freeze')
cache = args.inputs.resolve()
work = args.target.resolve()
mode = args.experiment


def compare(archive, names):
    # Different CPUs or numerical library versions can change floating-point formatting.
    def same_cell(x, y):
        if x == y:
            return True
        try:
            return math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10)
        except ValueError:
            return False

    def rows(path):
        with path.open(encoding='utf-8', newline='') as f:
            return list(csv.reader(f))

    count = exact = 0
    for name in names:
        ref_path, run_path = archive / name, work / name
        ref, actual = rows(ref_path), rows(run_path)
        if len(ref) != len(actual):
            raise ValueError(f'{name}: expected {len(ref) - 1} data rows, found {len(actual) - 1}')
        for i, (want, got) in enumerate(zip(ref, actual), start=1):
            if len(want) != len(got) or not all(same_cell(x, y) for x, y in zip(want, got)):
                raise ValueError(f'{name}: difference at row {i}, see {run_path}')
        count += len(ref) - 1
        exact += int(ref_path.read_bytes() == run_path.read_bytes())
    print(f'PASS {len(names)} tables, {count} data rows, {exact} byte-identical tables')


def semantic_totals():
    # Recompute the reported means from subgroup rows.
    import statistics
    from collections import defaultdict

    count = 0
    for stem, keys, dim, avg, columns in [
        (
            'mc',
            ('budget', 'method'),
            'task',
            'macro',
            'original_acc single_acc single_nll both_acc same_choice pooled_acc pooled_nll',
        ),
        (
            'ood_revised',
            ('budget', 'arm'),
            'subset',
            'macro',
            'acc nll both_orders_correct same pooled_acc',
        ),
        ('open', ('mode',), 'seed', 'mean', 'EM F1 changed_sequence_pct length'),
    ]:
        groups = defaultdict(list)
        with (root / 'semantic' / (stem + '.csv')).open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                groups[tuple(row[k] for k in keys)].append(row)
        for name, group in groups.items():
            (target,) = [r for r in group if r[dim] == avg]
            components = [r for r in group if r[dim] != avg]
            for key in columns.split():
                estimate = statistics.mean(float(r[key]) for r in components)
                if not math.isclose(estimate, float(target[key]), abs_tol=1e-10, rel_tol=1e-10):
                    raise ValueError(f'{stem}: inconsistent mean in {name}, {key}')
                count += 1
    if count != 526:
        raise ValueError(f'Expected 526 semantic means, found {count}')
    print(f'PASS {count} archived semantic means (arithmetic only)')


def initial(stem):
    with (src / (stem + '.jsonl')).open() as f:
        return json.loads(next(f))


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Input differs from the original study: {path}')


if mode == 'qwen':
    if not args.model or not args.b_run:
        parser.error('qwen needs both --model and --b-run.')
    model = args.model.resolve()
    previous = args.b_run.resolve()
    pair_dir = previous / 'PCAR_v0.1b'
    for key, digest in initial('extract16')['assets'].items():
        check_file(model / key, digest)
    for key in ['pairs15.tmp', 'features12.safetensors']:
        if not (pair_dir / key).is_file():
            parser.error(f'Missing {pair_dir / key}')

work.mkdir(parents=True, exist_ok=False)
env = worker_env(work, PCAR_INPUTS=str(cache), OPENBLAS_NUM_THREADS='1')
source = root / 'recency' if mode == 'recency' else src
for item in source.iterdir():
    if (
        item.suffix == '.py'
        or item.name == 'lineage.json'
        or (mode == 'scores' and item.suffix == '.jsonl')
    ):
        shutil.copyfile(item, work / item.name)


def run(*args):
    subprocess.run([sys.executable, '-B', '-u', *args], check=True, env=env, cwd=work)


def series(jobs):
    if args.isolated or mode not in ('scores', 'recency'):
        for job in jobs:
            run(*job)
    else:
        run(
            '-c',
            'import sys,json; from pcar_common.experiment import run_series; run_series(json.loads(sys.argv[1]))',
            json.dumps(jobs),
        )


if mode == 'recency':
    series(
        [
            [file]
            for file in [
                'bench.py',
                'confirm.py',
                'transfer.py',
                'summarize.py',
                'compare_transfer.py',
                'online.py',
            ]
        ]
    )
elif mode in ('lm', 'freeze'):
    for key, expected in initial(mode + '16')['hashes'].items():
        filename = f'book{key}.bin'
        path = cache / filename
        if not path.exists():
            run('-c', f'from books import data; data({int(key)})')
            path = work / filename
        check_file(path, expected)
    if args.deterministic:
        env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        (work / 'execution.json').write_text(
            json.dumps(
                dict(deterministic=True, CUBLAS_WORKSPACE_CONFIG=env['CUBLAS_WORKSPACE_CONFIG'])
            ),
            encoding='utf-8',
        )
        run(
            '-c',
            'import torch,runpy,sys; torch.use_deterministic_algorithms(True); runpy.run_path(sys.argv[1],run_name="__main__")',
            mode + '16.py',
        )
    else:
        run(mode + '16.py')
    run('analyze.py', mode + '16')
else:
    if mode == 'qwen':
        env['PCAR_INPUTS'] = str(pair_dir)
        env['PCAR_B_FEATURES'] = str(pair_dir / 'features12.safetensors')
        if (cache / 'tasks16.tmp').is_file():
            shutil.copyfile(cache / 'tasks16.tmp', work / 'tasks16.tmp')
        else:
            shutil.copyfile(previous / 'inputs' / 'tokens12.tmp', work / 'tokens12.tmp')
            run('prompt16.py', model)
        run('stream16.py', model, 'extract16.jsonl')
        run('profile16.py', model)
        run('head16.py', model, 'head16.jsonl')
        run('guard16.py', model)
    jobs = [
        ['analyze.py', *(['lm16', 'freeze16'] if mode == 'scores' else []), 'head16', 'guard16'],
        ['diagnose.py', 'head16', 'guard16'],
        ['policy.py', 'head16', 'guard16'],
    ]
    if mode == 'scores':
        jobs.append(['audit16.py'])
    series(jobs)
if mode not in ('recency', 'scores'):
    run('audit16.py', *([] if mode == 'scores' else ['--partial']))
if mode == 'scores':
    expected = ['lm16_scores', 'lm16_diff', 'freeze16_scores', 'freeze16_diff', 'guard16_latency']
    expected += [
        f'{h}16_{kind}' for h in ('head', 'guard') for kind in ('scores', 'cost', 'delta', 'policy')
    ]
    compare(src, [f'{name}.csv' for name in expected])
    semantic_totals()
elif mode == 'recency':
    compare(
        source,
        [
            'results_summary.csv',
            'confirm_summary.csv',
            'confirm_cut.csv',
            'confirm_contrasts.csv',
            'transfer_summary.csv',
        ],
    )
