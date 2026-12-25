"""Repeat one full-length causal-attention baseline twice with deterministic algorithms."""

import argparse, json, os, sys, tempfile
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    '--inputs', type=Path, default=Path(os.environ.get('PCAR_INPUTS', root.parent / 'inputs'))
)
args = p.parse_args()
os.environ['PCAR_INPUTS'] = str(args.inputs.resolve())
sys.path.insert(0, str(root / 'gpu'))
import lm16 as m

t = m.t
t.use_deterministic_algorithms(True)
t.set_num_threads(1)
m.check(8200)
t.cuda.set_per_process_memory_fraction(0.38)
t.cuda.set_stream(t.cuda.Stream())
with (root / 'gpu/lm16.jsonl').open() as file:
    old = json.loads(next(file))
    seed = old['plan']['seeds'][0]
    prior = next(
        r for r in map(json.loads, file) if r.get('seed') == seed and r.get('arm') == '0/short'
    )
m.P = old['plan']
m.hashes = {}
m.train = t.cat([m.get(i) for i in m.P['train']])
books = [m.get(i) for i in m.P['test']]
if {str(k): v for k, v in m.hashes.items()} != old['hashes']:
    raise ValueError('Input mismatch')
m.tests = {
    n: t.cat(
        [
            b[
                t.linspace(0, len(b) - n - 1, 1 if n == 4096 else 4, device='cuda').long()[:, None]
                + t.arange(n + 1, device='cuda')
            ]
            for b in books
        ]
    )
    for n in (128, 512, 4096)
}
with tempfile.TemporaryDirectory() as tmp:
    m.outfile = Path(tmp) / 'short.jsonl'
    for _ in range(2):
        m.run('0/short', seed)
        m.gc.collect()
        t.cuda.empty_cache()
    first, second = map(json.loads, m.outfile.read_bytes().splitlines())


def scores(row):
    if row['starts'] != prior['starts'] or row['data']['fixed']['steps'] != 160:
        raise ValueError('Not comparable')
    return m.np.concatenate(
        [row['data']['fixed'][k] for k in ('y', 'short', 'long', 'offset', 'cut')]
    )


a, b, c = map(scores, (first, second, prior))
print(
    json.dumps(
        dict(
            seed=seed,
            torch=t.__version__,
            arm='0/short',
            steps=160,
            points=len(a),
            fixed_nll=[r['loss'] for r in (first, second)],
            historical_nll=prior['loss'],
            max_abs_repeat=float(abs(a - b).max()),
            max_abs_vs_historical=float(abs(a - c).max()),
        )
    )
)
if not m.np.array_equal(a, b):
    raise RuntimeError('Deterministic trials differ')
