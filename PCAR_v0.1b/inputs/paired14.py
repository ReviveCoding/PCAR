"""Build both option orders for questions outside the v12 and v13 samples."""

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
    rev = []
    hashes = {}
    excluded_rows = json.loads(Path('../dedup_a/tokens12.tmp').read_text())[0]
    seen.update(tuple(x[3]) for x in excluded_rows)
    rng = np.random.default_rng(141407)
    fetch = partial(fetch_record, hashes, prior=meta['hashes'])
    ids = partial(prompt_ids, tok)

    def choose(task, pool, size):
        n = choose_pairs(task, pool, size, rng=rng, ids=ids, seen=seen, out=out, rev=rev)
        print(task, n, flush=True)
        assert n >= 10

    def sg(task):
        try:
            doc = zipfile.ZipFile(
                io.BytesIO(
                    fetch(
                        task,
                        'https://dl.fbaipublicfiles.com/glue/superglue/data/v2/' + task + '.zip',
                    )
                )
            )
            return [json.loads(x) for x in doc.read(task + '/val.jsonl').splitlines()]
        except Exception as err:
            print(task, str(err)[:70])
            items = []
            for j in range(0, {'WiC': 638, 'RTE': 277, 'CB': 56}[task], 100):
                a = fetch(
                    task + str(j),
                    'https://datasets-server.huggingface.co/rows?dataset=aps%2Fsuper_glue&config='
                    + task.lower()
                    + '&split=validation&offset='
                    + str(j)
                    + '&length=100',
                )
                items.extend(v['row'] for v in json.loads(a)['rows'])
            for x in items:
                if task == 'WiC':
                    x['label'] = bool(x['label'])
                else:
                    x['label'] = 'entailment' if x['label'] == 0 else 'other'
            return items

    for task in ['WiC', 'RTE', 'CB', 'CSQA']:
        try:
            if task == 'WiC':
                a = sg(task)
                assert all(type(x['label']) == bool for x in a)
                choose(
                    task,
                    [
                        (
                            x['sentence1']
                            + '\n'
                            + x['sentence2']
                            + '\nDoes the word "'
                            + x['word']
                            + '" have the same meaning in both sentences?',
                            ['Yes', 'No'],
                            int(not x['label']),
                            norm(x['word']),
                        )
                        for x in a
                    ],
                    384,
                )
            elif task in ('RTE', 'CB'):
                a = sg(task)
                assert all(
                    x['label']
                    in ['entailment', 'not_entailment', 'neutral', 'contradiction', 'other']
                    for x in a
                )
                choose(
                    task,
                    [
                        (
                            'Premise: '
                            + x['premise']
                            + '\nHypothesis: '
                            + x['hypothesis']
                            + '\nIs this hypothesis necessarily true given the premise?',
                            ['Yes', 'No'],
                            int(x['label'] != 'entailment'),
                            norm(x['premise']),
                        )
                        for x in a
                    ],
                    277,
                )
            else:
                raw = fetch('csqa', 'https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl')
                pool = []
                for line in raw.splitlines():
                    x = json.loads(line)
                    q = x['question']
                    a = q['choices']
                    y = [v['label'] for v in a].index(x['answerKey'])
                    bad = int(rng.choice([i for i in range(len(a)) if i != y]))
                    pool.append((q['stem'], [a[y]['text'], a[bad]['text']], 0, norm(q['stem'])))
                choose(task, pool, 320)
        except Exception as e:
            print('skip', task, str(e)[:130])
    assert len(out) == 942
    assert (
        sha(json.dumps(out).encode())
        == 'dc9dc39ad1bb1d5c2484076e010e8431db1d112d97e59ded8ede5dd7546f4b55'
    )
    out += rev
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
    with open('pairs14.tmp', 'x') as f:
        json.dump([a, b], f)
