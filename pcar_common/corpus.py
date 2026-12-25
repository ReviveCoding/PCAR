"""Construct binary classification inputs and exclude previously sampled questions."""

from pathlib import Path
import io, urllib.request, json, zipfile, sys, re, collections
import numpy as np
from xml.etree import ElementTree as ET
from .integrity import sha, require
from functools import partial


def norm(t):
    return ''.join(c for c in t.casefold() if c.isalnum())


def fetch_record(hashes, key, url, *, timeout=60, prior=None):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = response.read()
    digest = sha(data)
    hashes[key] = digest
    if prior is not None and key in prior:
        require(digest == prior[key], key)
    return data


# Qwen2.5-7B-Instruct, revision a09a35458c70. The fixed system turn and
# reply marker are delimited by special tokens, so only the user turn needs BPE.
_QWEN_SYSTEM_TURN = (151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198)
_QWEN_TURN_START = 151644
_QWEN_REPLY_PREFIX = (151645, 198, 151644, 77091, 198)


def prompt_ids(tok, q, opts):
    """Encode the two options in the order supplied by the sampler."""
    user_turn = f"user\n{q}\nA. {opts[0]}\nB. {opts[1]}\nRespond with A or B only."
    tokens = tok.encode(user_turn, add_special_tokens=False).ids
    return [*_QWEN_SYSTEM_TURN, _QWEN_TURN_START, *tokens, *_QWEN_REPLY_PREFIX]


def choose_pairs(task, pool, size, *, rng, ids, seen, out, rev=None, strict=False):
    """Exclude both option orders before drawing the next pair."""
    used = set()
    n = 0
    for j in rng.permutation(len(pool)):
        question, options, y, key = pool[j]
        if key in used or (strict and (not key or norm(options[0]) == norm(options[1]))):
            continue
        variants = [ids(question, options), ids(question, options[::-1])]
        if max(map(len, variants)) > 128:
            continue
        fingerprints = [tuple(v) for v in variants]
        if not seen.isdisjoint(fingerprints):
            continue
        used.add(key)
        swap_order = int(rng.integers(2))
        out.append([task, int(j), int(y) ^ swap_order, variants[swap_order]])
        if rev is not None:
            rev.append([task + '_swap', int(j), int(y) ^ swap_order ^ 1, variants[1 - swap_order]])
        seen.update(fingerprints)
        n += 1
        if n == size:
            break
    return n


def build(tok):
    hashes = {}
    rows = []
    rng = np.random.default_rng(122301)
    raw = partial(fetch_record, hashes, timeout=90)
    ids = partial(prompt_ids, tok)

    def add(name, g, items):
        swap_order = int(rng.integers(2))
        block = []
        for q, a, y in items:
            u = ids(q, a[::-1] if swap_order else a)
            if len(u) > 128:
                return False
            block.append([name, int(g), int(y) ^ swap_order, u])
        rows.extend(block)
        return True

    z = zipfile.ZipFile(
        io.BytesIO(
            raw(
                'wino',
                'https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip',
            )
        )
    )

    def win(k):
        g = collections.defaultdict(list)
        with z.open('winogrande_1.1/' + k + '.jsonl') as source:
            for line in source:
                x = json.loads(line)
                g[x['qID'].rsplit('-', 1)[0]].append(x)
        return g

    dev = win('dev')
    seen = set(norm(a['sentence']) for v in dev.values() for a in v)
    for src in ('dev', 'train_xl'):
        vals = list((k, v) for k, v in (dev if src == 'dev' else win(src)).items() if len(v) == 2)
        n = 0
        for j in rng.permutation(len(vals)):
            k, v = vals[j]
            if v[0]['answer'] == v[1]['answer'] or any(
                norm(v[0][c]) != norm(v[1][c]) for c in ('option1', 'option2')
            ):
                continue
            if src != 'dev' and (k in dev or any(norm(a['sentence']) in seen for a in v)):
                continue
            name = 'wino' if src == 'dev' else ('fit_w' if n < 512 else 'dev_w')
            if add(
                name,
                j,
                [
                    (
                        'Fill in the blank in this sentence.\n' + a['sentence'],
                        [a['option1'], a['option2']],
                        int(a['answer']) - 1,
                    )
                    for a in v
                ],
            ):
                n += 1
                seen.update(norm(a['sentence']) for a in v)
            if n == (270 if src == 'dev' else 608):
                break
        assert n == (270 if src == 'dev' else 608), n

    def fetch(k):
        tree = ET.fromstring(
            raw(
                k,
                'https://raw.githubusercontent.com/phosseini/causal-reasoning/main/data/copa/original/'
                + k
                + '.xml',
            )
        )
        for a in tree:
            p, x, y = [a.find(f).text for f in ('p', 'a1', 'a2')]
            yield (
                'Which option is the more plausible '
                + a.get('asks-for')
                + ' of the following event?\n'
                + p,
                [x, y],
                int(a.get('most-plausible-alternative')) - 1,
                [norm(p), norm(x), norm(y)],
            )

    b = list(fetch('BCOPA-CE'))
    c = list(fetch('copa-test'))
    tr = list(fetch('balanced-copa-dev-all'))
    ban = {s for item in b + c for s in item[-1]}
    for j in range(500):
        assert b[j][1] == b[500 + j][1] and b[j][2] != b[500 + j][2]
        add('bcopa', j, [b[j][:3], b[500 + j][:3]])
        add('copa', j, [c[j][:3]])
    n = 0
    used = set()
    for j in rng.permutation(len(tr) // 2):
        v = tr[2 * j : 2 * j + 2]
        w = {s for x in v for s in x[-1]}
        if not w.isdisjoint(ban) or not w.isdisjoint(used):
            continue
        if add('fit_c' if n < 320 else 'dev_c', j, [a[:3] for a in v]):
            used.update(w)
            n += 1
        if n == 400:
            break
    assert n >= 370, n
    z = zipfile.ZipFile(
        io.BytesIO(
            raw(
                'piqa',
                'https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip',
            )
        )
    )
    p = [json.loads(s) for s in z.read('physicaliqa-train-dev/dev.jsonl').splitlines()]
    y = [int(s) for s in z.read('physicaliqa-train-dev/dev-labels.lst').splitlines()]
    n = 0
    used = set()
    for j in rng.permutation(len(p)):
        x = p[j]
        g = norm(x['goal'])
        if g in used:
            continue
        if add(
            'piqa',
            j,
            [
                (
                    'Which method better achieves this goal?\n' + x['goal'],
                    [x['sol1'], x['sol2']],
                    y[j],
                )
            ],
        ):
            n += 1
            used.add(g)
        if n == 480:
            break
    assert n == 480
    s = zipfile.ZipFile(
        io.BytesIO(
            raw('science', 'https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip')
        )
    )
    arr = s.read('SciTailV1.1/tsv_format/scitail_1.0_test.tsv').decode().splitlines()
    gg = collections.defaultdict(lambda: [[], []])
    used = set()
    for j in rng.permutation(len(arr)):
        a, h, v = arr[j].split('\t')
        premise = norm(a)
        if premise in used:
            continue
        used.add(premise)
        gg[norm(h)][int(v != 'entails')].append(
            (
                'Premise: '
                + a
                + '\nHypothesis: '
                + h
                + '\nIs this hypothesis necessarily true given the premise?',
                ['Yes', 'No'],
                int(v != 'entails'),
            )
        )
    for j, r in enumerate(gg.values()):
        if all(r):
            add('science', j, [a[0] for a in r])
    assert [tok.encode(v, add_special_tokens=False).ids for v in 'AB'] == [[32], [33]]
    return rows, dict(
        hashes=hashes,
        counts=dict(collections.Counter(a[0] for a in rows)),
        input=sha(json.dumps(rows).encode()),
        sizes=[min(len(z[-1]) for z in rows), max(len(z[-1]) for z in rows)],
    )


def main():
    from tokenizers import Tokenizer

    rows, meta = build(Tokenizer.from_file(str(Path(sys.argv[1]) / 'tokenizer.json')))
    print(meta, flush=True)
    with open('tokens12.tmp', 'x') as f:
        json.dump([rows, meta], f)


if __name__ == '__main__':
    main()
