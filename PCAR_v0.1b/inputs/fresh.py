"""Sample evaluation questions after excluding the original v12 inputs."""

import json, hashlib, io, sys, zipfile, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
from functools import partial
from pcar_common.corpus import norm, sha, choose_pairs, prompt_ids, fetch_record
import numpy as np


def fresh(tok, prior):
    prior_rows, meta = json.loads(prior.read_text())
    seen = set(tuple(x[3]) for x in prior_rows)
    out = []
    hashes = {}
    rng = np.random.default_rng(130709)
    fetch = partial(fetch_record, hashes, prior=meta['hashes'])
    ids = partial(prompt_ids, tok)

    def choose(task, pool, size):
        n = choose_pairs(task, pool, size, rng=rng, ids=ids, seen=seen, out=out)
        print(task, n, flush=True)
        assert n == size or (task in ('s_new', 'b_new') and n >= 12)

    z = zipfile.ZipFile(
        io.BytesIO(
            fetch(
                'wino',
                'https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip',
            )
        )
    )
    vals = [json.loads(x) for x in z.read('winogrande_1.1/dev.jsonl').splitlines()]
    groups = {}
    for x in vals:
        groups.setdefault(x['qID'].rsplit('-', 1)[0], []).append(x)

    def wrow(x):
        return (
            'Fill in the blank in this sentence.\n' + x['sentence'],
            [x['option1'], x['option2']],
            int(x['answer']) - 1,
            x['qID'].rsplit('-', 1)[0],
        )

    forbidden = {
        k
        for k, g in groups.items()
        if any(tuple(ids(wrow(x)[0], a)) in seen for x in g for a in [wrow(x)[1], wrow(x)[1][::-1]])
    }
    choose('w_new', [wrow(x) for x in vals if wrow(x)[3] not in forbidden], 320)
    z = zipfile.ZipFile(
        io.BytesIO(
            fetch(
                'piqa',
                'https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip',
            )
        )
    )
    p = [json.loads(s) for s in z.read('physicaliqa-train-dev/dev.jsonl').splitlines()]
    y = [int(s) for s in z.read('physicaliqa-train-dev/dev-labels.lst').splitlines()]
    seen_goals = {norm(p[j]['goal']) for name, j, _, _ in prior_rows if name == 'piqa'}
    choose(
        'p_new',
        [
            (
                'Which method better achieves this goal?\n' + x['goal'],
                [x['sol1'], x['sol2']],
                yy,
                norm(x['goal']),
            )
            for x, yy in zip(p, y)
            if norm(x['goal']) not in seen_goals
        ],
        384,
    )
    s = zipfile.ZipFile(
        io.BytesIO(
            fetch('science', 'https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip')
        )
    )
    arr = s.read('SciTailV1.1/tsv_format/scitail_1.0_test.tsv').decode().splitlines()

    def srow(x):
        a, h, v = x.split('\t')
        return (
            'Premise: '
            + a
            + '\nHypothesis: '
            + h
            + '\nIs this hypothesis necessarily true given the premise?',
            ['Yes', 'No'],
            int(v != 'entails'),
            norm(h),
        )

    forbidden = set()
    prem = set()
    for x in arr:
        q, op, y, k = srow(x)
        if any(tuple(ids(q, a)) in seen for a in (op, op[::-1])):
            forbidden.add(k)
            prem.add(norm(x.split('\t')[0]))
    choose(
        's_new',
        [
            srow(x)
            for x in arr
            if srow(x)[3] not in forbidden and norm(x.split('\t')[0]) not in prem
        ],
        192,
    )
    try:
        doc = zipfile.ZipFile(
            io.BytesIO(
                fetch('BoolQ', 'https://dl.fbaipublicfiles.com/glue/superglue/data/v2/BoolQ.zip')
            )
        )
        items = [json.loads(x) for x in doc.read('BoolQ/val.jsonl').splitlines()]
        for x in items:
            x['answer'] = x['label']
    except Exception as err:
        print(str(err)[:70])
        items = []
        for j in range(0, 900, 100):
            a = fetch(
                'boolq_' + str(j),
                'https://datasets-server.huggingface.co/rows?dataset=google%2Fboolq&config=default&split=validation&offset='
                + str(j)
                + '&length=100',
            )
            items.extend(v['row'] for v in json.loads(a)['rows'])
    choose(
        'b_new',
        [
            (
                x['passage'] + '\nQuestion: ' + x['question'].rstrip('?') + '?',
                ['Yes', 'No'],
                int(not x['answer']),
                norm(x['passage']),
            )
            for x in items
        ],
        256,
    )
    return out, dict(
        input=sha(json.dumps(out).encode()),
        hashes=hashes,
        sizes=[min(len(r[-1]) for r in out), max(len(r[-1]) for r in out)],
        prior=meta['input'],
    )


if __name__ == '__main__':
    a, b = fresh(
        Tokenizer.from_file(str(Path(sys.argv[1]) / 'tokenizer.json')),
        Path('../inputs/tokens12.tmp'),
    )
    print(b)
    with open('tokens12.tmp', 'x') as f:
        json.dump([a, b], f)
