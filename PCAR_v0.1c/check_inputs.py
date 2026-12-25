"""Validate the staged PCAR v0.1c inputs against the archived runs, without a GPU."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from gpu.inputs import paired_rows
from pcar_common.books import verified_lengths
from pcar_common.integrity import offsets_digest, require, sha, token_rows

HERE = Path(__file__).resolve().parent
GPU = HERE / 'gpu'


def lines(name):
    with (GPU / (name + '.jsonl')).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def books(folder):
    rows = lines('lm16')
    config = next(rows)
    # The three training books occur in both manifests. Read each only once.
    digests = config['hashes'].copy()
    for key, digest in next(lines('freeze16'))['hashes'].items():
        require(digests.setdefault(key, digest) == digest, f'Conflicting book {key}')
    lengths = verified_lengths(folder, digests)
    n = sum(lengths[key] for key in config['plan']['train'])
    # All ten arms use the same offset stream for a given seed.
    seeds = {}
    total = 0
    for row in rows:
        if row['tag'] != 'run':
            continue
        seed = row['seed']
        if seed not in seeds:
            offsets = np.random.default_rng(seed).integers(0, n - 512, 1800, dtype=np.int64)
            seeds[seed] = offsets_digest(offsets)
        require(seeds[seed] == row['starts'], ('lm16', seed, row['arm']))
        total += 1
    require(len(lengths) == 17 and total == 40, 'Missing book or sampling logs')
    print(f'PASS books={len(lengths)} LM sampling records={total}')


def questions(folder):
    config, *_, end = lines('extract16')
    token_rows(folder/'tokens12.tmp', config['meta']['train_source'], 4822)
    rows = token_rows(folder/'tasks16.tmp', config['meta']['input'], 2304)
    groups = [[a, g, y, len(ids)] for a, g, y, ids in rows]
    require(sha(json.dumps(groups, separators=(',', ':')).encode()) == end['groups'], 'Qwen group order')
    prior = paired_rows(folder / 'pairs15.tmp')
    ordered = [r for pair in zip(prior[:1152], prior[1152:]) for r in pair]
    groups += [[a, g, y, len(ids)] for a, g, y, ids in ordered]
    require(not {tuple(r[3]) for r in rows[:1280]}.intersection(tuple(r[3]) for r in rows[1280:] + ordered),
            'Test token overlap')
    for name in ('head16', 'guard16'):
        require(groups[1280:] == next(lines(name))['groups'], f'{name}: labels or order')
    print(f'PASS token files=3 test rows={len(groups)-1280} Qwen heads=2')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path(os.getenv('PCAR_INPUTS', HERE.parent / 'inputs')))
    path = p.parse_args().inputs
    books(path)
    questions(path)
