"""Sample HellaSwag, ARC-C, OpenBookQA and PIQA in both option orders."""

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
    seen.update(tuple(x[3]) for x in json.loads(Path('../dedup_b/pairs14.tmp').read_text())[0])
    rng = np.random.default_rng(151413)
    fetch = partial(fetch_record, hashes, prior=meta['hashes'])
    ids = partial(prompt_ids, tok)

    def choose(task, pool, size):
        n = choose_pairs(
            task, pool, size, rng=rng, ids=ids, seen=seen, out=out, rev=rev, strict=True
        )
        print(task, n, flush=True)
        assert n >= 10

    def binary(q, opts, y, key):
        neg = int(rng.choice([i for i in range(len(opts)) if i != y]))
        return q, [opts[y], opts[neg]], 0, norm(key)

    for task in ('HellaSwag', 'ARC-C', 'OBQA', 'PIQA'):
        try:
            pool = []
            if task == 'HellaSwag':
                items = []
                for j in (0, 100, 200, 300, 400, 500, 600, 700):
                    body = fetch(
                        task + str(j),
                        'https://datasets-server.huggingface.co/rows?dataset=Rowan%2Fhellaswag&config=default&split=validation&offset='
                        + str(j)
                        + '&length=100',
                    )
                    items.extend(x['row'] for x in json.loads(body)['rows'])
                src = '\n'.join(json.dumps(x) for x in items)
                for line in src.splitlines():
                    x = json.loads(line)
                    pool.append(
                        binary(
                            'Select the most plausible continuation.\n' + x['ctx'],
                            x['endings'],
                            int(x['label']),
                            x['source_id'],
                        )
                    )
            elif task in ('ARC-C', 'OBQA'):
                if task == 'ARC-C':
                    url = 'https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip'
                    end = 'ARC-Challenge-Test.jsonl'
                else:
                    url = 'https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip'
                    end = 'Main/test.jsonl'
                try:
                    z = zipfile.ZipFile(io.BytesIO(fetch(task, url)))
                    src = z.read(next(v for v in z.namelist() if v.endswith(end)))
                except Exception:
                    if task != 'ARC-C':
                        raise
                    items = []
                    for j in (0, 100, 200, 300, 400, 500):
                        body = fetch(
                            task + str(j),
                            'https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-Challenge&split=test&offset='
                            + str(j)
                            + '&length=100',
                        )
                        for w in json.loads(body)['rows']:
                            x = w['row']
                            x['question'] = {
                                'stem': x['question'],
                                'choices': [
                                    dict(text=a, label=b)
                                    for a, b in zip(x['choices']['text'], x['choices']['label'])
                                ],
                            }
                            items.append(x)
                    src = '\n'.join(json.dumps(x) for x in items)
                for line in src.splitlines():
                    x = json.loads(line)
                    q = x['question']
                    a = q['choices']
                    labels = [v['label'] for v in a]
                    if x['answerKey'] not in labels:
                        continue
                    pool.append(
                        binary(
                            q['stem'],
                            [v['text'] for v in a],
                            labels.index(x['answerKey']),
                            q['stem'],
                        )
                    )
            else:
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
                seen_goals = {
                    norm(
                        tok.decode(list(v))
                        .split('Which method better achieves this goal?\n')[-1]
                        .split('\nA. ')[0]
                    )
                    for v in seen
                }
                pool = [
                    (
                        'Which method better achieves this goal?\n' + x['goal'],
                        [x['sol1'], x['sol2']],
                        yy,
                        norm(x['goal']),
                    )
                    for x, yy in zip(p, y)
                    if norm(x['goal']) not in seen_goals
                ]
            choose(task, pool, 288)
        except Exception as e:
            print('skip', task, str(e)[:130])
    assert len(out) >= 864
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
    with open('pairs15.tmp', 'x') as f:
        json.dump([a, b], f)
