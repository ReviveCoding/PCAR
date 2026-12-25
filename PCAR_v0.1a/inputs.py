"""Verify Gutenberg editions and training windows for the two-slot decoder."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

from pathlib import Path
import json
import os
import argparse

from pcar_common.books import body, sections
from pcar_common.integrity import offsets_digest, sha

ROOT = Path(__file__).resolve().parent
EVIDENCE = json.loads((ROOT / 'evidence.json').read_bytes())
SHARED_1342 = 'db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883'
BODY_1342 = '43d21a8bff4828ff7bf966f928187b6885a0ed50abd16433bc41d7d73740021c'
ISBN = b'Isbn (html): 979-8-238-01342-8\r\n\r\n'


def historical(raw, reference):
    # Book 1342 shares the footer of book 1661 after the title line.
    if sha(reference) != EVIDENCE['book_sha256']['1661']:
        raise ValueError('Unverified template source 1661')
    if sha(raw) != SHARED_1342:
        raise ValueError('Unexpected source revision of 1342')
    header, body, footer = sections(raw)
    if header.count(ISBN) != 1 or sha(body) != BODY_1342:
        raise ValueError('Unexpected book 1342 layout or text')
    template = sections(reference)[2]
    original = (
        header.replace(ISBN, b'', 1)
        + body
        + footer[: footer.index(b'\n')]
        + template[template.index(b'\n') :]
    )
    if sha(original) != EVIDENCE['book_sha256']['1342'] or sections(original)[1] != body:
        raise ValueError('Historical input restoration failed')
    return original


def validated(root, number):
    path = Path(root) / f'book{number}.bin'
    raw = path.read_bytes()
    source = sha(raw)
    if number == 1342 and source == SHARED_1342:
        raw = historical(raw, (Path(root) / 'book1661.bin').read_bytes())
    elif source != EVIDENCE['book_sha256'][str(number)]:
        raise ValueError(f'Book digest mismatch: {path}')
    return raw, source


def verify(folder):
    lengths, checks = {}, {}
    for k in EVIDENCE['book_sha256']:
        raw, source = validated(folder, int(k))
        text = body(raw)
        lengths[int(k)] = len(text)
        checks[k] = dict(source=source, historical=sha(raw), body=sha(text), nbytes=len(text))
    size = sum(lengths[b] for b in EVIDENCE['training'])
    count = 0
    for suite in EVIDENCE['suites'].values():
        cfg = suite['config']
        for trial in suite['trials']:
            starts = offsets(size, cfg, trial)
            count += starts.size
    return dict(books=checks, training_bytes=size, sampled_offsets=count)


def offsets(size, cfg, trial):
    import numpy as np

    rng = np.random.default_rng(trial['seed'])
    starts = rng.integers(0, size - cfg['seq'], size=(cfg['steps'], cfg['batch']), dtype=np.int64)
    if offsets_digest(starts) != trial['offsets_sha256']:
        raise ValueError('Window selection differs from the original run')
    return starts


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        '--inputs', default=Path(os.environ.get('PCAR_INPUTS', ROOT.parent / 'inputs')), type=Path
    )
    cfg = cli.parse_args()
    print(json.dumps(verify(cfg.inputs), indent=2))
