"""Verify the v0.1b tables, readout weights and optional external inputs."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

from pathlib import Path
import argparse, collections, csv, json, math, struct

from pcar_common.books import verified_lengths
from pcar_common.integrity import require, sha, token_rows, unpack

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / 'provenance.json').read_bytes())


def evidence():
    for name, digest in META['retained_sha256'].items():
        require(sha((ROOT / name).read_bytes()) == digest, name)
    for src, modes, seed in [
        ('trained', {'v15', 'v15ce', 'energy', 'linear', 'permuted'}, 15173),
        ('bound', {'v15'}, 15413),
    ]:
        rows = [
            json.loads(x) for x in (ROOT / 'large' / (src + '.jsonl')).read_bytes().splitlines()
        ]
        require(len(rows) == len(modes) and {r['mode'] for r in rows} == modes, src)
        for r in rows:
            require((r['seed'], r['budget'], r['steps']) == (seed, 'fixed', 78), src)
            for k, n in [('a', 168), ('s', 3584), ('r', 3584), ('c', 1), ('b', 1)]:
                v = struct.unpack(f'<{n}f', unpack(r['params'][k]))
                require(all(map(math.isfinite, v)), (src, k))
    with (ROOT / 'results.csv').open(newline='') as f:
        table = list(csv.DictReader(f))
    keys = {(r['study'], r['budget'], r['model']) for r in table}
    require(len(keys) == len(table) == 160, 'summary keys')
    require(
        collections.Counter(r['study'] for r in table)
        == {'main15': 22, 'fuse15': 21, 'new': 52, 'context_pairs': 52, 'old_tasks': 13},
        'study sizes',
    )
    for r in table:
        require(0 < float(r['NLL']) < math.inf, 'NLL')
        if r['unit'] == 'binary_choice':
            require(0 <= float(r['both_pct']) <= float(r['accuracy_pct']) <= 100, 'accuracy')
    return dict(retained_files=len(META['retained_sha256']), readouts=6, summary_rows=len(table))


def books(folder):
    train = json.loads((ROOT / 'gpu/mainplan.json').read_bytes())['train']
    lengths = verified_lengths(folder, META['books'])
    length = sum(lengths[key] for key in train)
    require(length == 2596726, 'training bytes')
    return dict(books=len(META['books']), training_bytes=length)


def tokens(train, test):
    old = token_rows(train / 'tokens12.tmp', META['rows']['tokens12.tmp'])
    new = token_rows(test / 'pairs15.tmp', META['rows']['pairs15.tmp'])
    fit = [r for r in old if r[0].startswith('fit_')]
    dev = [r for r in old if r[0].startswith('dev_')]
    secondary = [r for r in old if r[0] in ('wino', 'bcopa')]
    sizes = [len(x) for x in (old, fit, dev, new, secondary)]
    require(sizes == [4822, 1664, 352, 2304, 1540], 'Qwen split sizes')
    require(
        not {tuple(r[3]) for r in fit + dev} & {tuple(r[3]) for r in new + secondary},
        'test overlap',
    )
    require(
        all(
            a[0] + '_swap' == b[0] and a[1] == b[1] and a[2] + b[2] == 1
            for a, b in zip(new[:1152], new[1152:])
        ),
        'option order',
    )
    freq = json.loads((ROOT / 'large/frequency.json').read_bytes())
    counts = collections.Counter(token for row in fit for token in set(row[3]))
    require(
        freq['size'] == len(fit) and freq['source'] == META['rows']['tokens12.tmp'],
        'frequency source',
    )
    require(
        all(
            n == counts[i] for i, n in enumerate(struct.unpack('<152064H', unpack(freq['counts'])))
        ),
        'training frequencies',
    )
    return dict(
        fit=len(fit),
        dev=len(dev),
        primary=len(new),
        secondary=len(secondary),
        frequency_bins=152064,
    )


def model(folder):
    for name, digest in META['model']['assets'].items():
        require(sha((folder / name).read_bytes()) == digest, name)
    index = json.loads((folder / 'model.safetensors.index.json').read_bytes())
    shards = set(index['weight_map'].values())
    weight_size = 0
    for name in shards:
        path = folder / name
        with path.open('rb') as f:
            header_size = struct.unpack('<Q', f.read(8))[0]
            require(0 < header_size <= 2**26, name)
            header = json.loads(f.read(header_size))
            require(
                set(header) - {'__metadata__'}
                == {k for k, v in index['weight_map'].items() if v == name},
                name,
            )
            end = max(x['data_offsets'][1] for k, x in header.items() if k != '__metadata__')
            require(header_size + 8 + end == path.stat().st_size, name)
            weight_size += end
    require(weight_size == index['metadata']['total_size'] == 15231233024, 'weight size')
    return dict(model_metadata_hashes=3, shard_headers=len(shards), weight_bytes=weight_size)


def sibling(folder):
    """Recompute frozen Qwen metrics from the shared v0.1c evaluation split."""
    import numpy as np

    records = []
    for name in ('head16', 'guard16'):
        with (folder / 'gpu' / (name + '.jsonl')).open('rb') as f:
            data = json.loads(next(f))
        rows = data['groups'][-2304:]
        z = np.frombuffer(unpack(data['frozen']), '<f4')[-2304:].astype(float)
        require(
            all(
                a[0] + '_swap' == b[0] and a[1] == b[1] and a[2] + b[2] == 1
                for a, b in zip(rows[::2], rows[1::2])
            ),
            name + ' order',
        )
        require(
            collections.Counter(r[0] for r in rows[::2])
            == {'HellaSwag': 288, 'ARC-C': 288, 'OBQA': 288, 'PIQA': 288},
            name + ' coverage',
        )
        y = np.array([r[2] for r in rows])
        correct = (z > 0) == y
        measures = [
            np.mean(np.logaddexp(0, z) - y * z),
            correct.mean() * 100,
            correct.reshape(-1, 2).all(1).mean() * 100,
        ]
        records.append((rows, z))
    require(
        records[0][0] == records[1][0] and np.array_equal(records[0][1], records[1][1]),
        'C frozen views',
    )
    with (ROOT / 'results.csv').open(newline='') as f:
        base = [r for r in csv.DictReader(f) if r['study'] == 'new' and r['model'] == 'base']
    require(
        len(base) == 2
        and all(
            abs(float(r[k]) - v) < 1e-11
            for r in base
            for k, v in zip(('NLL', 'accuracy_pct', 'both_pct'), measures)
        ),
        'B frozen metrics',
    )
    return dict(
        frozen_pairs=1152, frozen_nll=measures[0], accuracy_pct=measures[1], both_pct=measures[2]
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--model', type=Path)
    p.add_argument('--sibling', type=Path, help='PCAR_v0.1c directory with retained frozen outputs')
    args = p.parse_args()
    result = evidence()
    if args.inputs:
        result.update(books(args.inputs))
        result.update(tokens(args.inputs, args.inputs))
    if args.model:
        result.update(model(args.model))
    if args.sibling:
        result.update(sibling(args.sibling))
    print(json.dumps(result))
