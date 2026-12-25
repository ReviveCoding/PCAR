"""Build both option orders for training and four held-out classification tasks."""

from pathlib import Path
from inputs import find_input
from pcar_common.corpus import prompt_ids
import json, numpy as np, sys, time, hashlib
from urllib.request import urlopen
from tokenizers import Tokenizer

sha = lambda b: hashlib.sha256(b).hexdigest()
tok = Tokenizer.from_file(str(Path(sys.argv[1]) / 'tokenizer.json'))
rows = []
rng = np.random.default_rng(16361)
hashes = {}
cache = find_input('tokens12.tmp')
training_rows, info = json.loads(cache.read_text())
assert sha(json.dumps(training_rows).encode()) == info['input']


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def append(src, name, idx, y, ids):
    a = tok.decode(ids, skip_special_tokens=False)
    if a.count('\nA. ') != 1 or a.count('\nB. ') != 1:
        return False
    start, b = a.rsplit('\nA. ', 1)
    opt, b = b.rsplit('\nB. ', 1)
    opt2, suffix = b.rsplit('\nRespond with A or B only.', 1)
    swap = enc(start + '\nA. ' + opt2 + '\nB. ' + opt + '\nRespond with A or B only.' + suffix)
    if len(swap) > 128 or len(ids) > 128 or ids == swap:
        return False
    if ids != enc(a):
        return False
    for z, v in [(ids, y), (swap, 1 - y)]:
        rows.append([src + '_' + name, idx, int(v), z])
    return True


for split, n in [('fit', 128), ('dev', 32)]:
    for name in ('w', 'c'):
        a = [j for j in training_rows if j[0] == split + '_' + name]
        assert len(a) % 2 == 0
        accepted = 0
        for i in rng.permutation(len(a) // 2):
            row_start = len(rows)
            for tag, g, y, ids in a[2 * i : 2 * i + 2]:
                append(split, name, g, y, ids)
            if len(rows) - row_start != 4:
                del rows[row_start:]
                continue
            accepted += 1
            if accepted == n:
                break
        assert accepted == n
print('fit+dev', len(rows), flush=True)


def fetch(group, k):
    cfg = {
        'paws': 'google-research-datasets/paws&config=labeled_final',
        'qnli': 'nyu-mll/glue&config=qnli',
        'mrpc': 'nyu-mll/glue&config=mrpc',
        'boolq': 'aps/super_glue&config=boolq',
    }[group]
    url = (
        'https://datasets-server.huggingface.co/rows?dataset='
        + cfg
        + '&split=validation&offset='
        + str(k)
        + '&length=100'
    )
    f = Path(group + str(k) + '.data')
    if f.exists():
        b = f.read_bytes()
    else:
        for j in range(3):
            try:
                b = urlopen(url, timeout=18).read()
                break
            except Exception as e:
                if j == 2:
                    raise
                time.sleep(2)
        f.write_bytes(b)
    hashes[url] = sha(b)
    a = json.loads(b)
    names = next(g for g in a['features'] if g['name'] == 'label')['type']['names']
    return [(j['row_idx'], j['row'], names[j['row']['label']]) for j in a['rows']]


for name in ('paws', 'qnli', 'mrpc', 'boolq'):
    accepted = 0
    seen = set()
    counts = {}
    for k in range(0, 600, 100):
        for idx, x, lab in fetch(name, k):
            if name in ('paws', 'mrpc'):
                s = (
                    x['sentence1']
                    + '\n'
                    + x['sentence2']
                    + '\nDo the two sentences convey the same meaning?'
                )
                yes = x['label'] == 1
            elif name == 'qnli':
                s = (
                    x['sentence']
                    + '\nQuestion: '
                    + x['question']
                    + '\nDoes the sentence contain the answer to the question?'
                )
                yes = lab == 'entailment'
            else:
                s = x['passage'] + '\n' + x['question'].strip('?') + '?'
                yes = lab == 'True'
            if s in seen:
                continue
            seen.add(s)
            swap_order = int(rng.integers(2))
            options = ['No', 'Yes'][:: 1 - 2 * swap_order]
            ids = prompt_ids(tok, s, options)
            if append('test', name, idx, int(yes) ^ swap_order, ids):
                accepted += 1
                counts[lab] = counts.get(lab, 0) + 1
            if accepted == 128:
                break
        if accepted == 128:
            break
    print(name, accepted, counts, flush=True)
    assert accepted >= 60 and len(counts) == 2
assert not {tuple(x[3]) for x in rows[:1024]} & {tuple(x[3]) for x in rows[1024:]}
meta = dict(
    input=sha(json.dumps(rows).encode()),
    hashes=hashes,
    train_source=info['input'],
    sizes=[min(len(a[-1]) for a in rows), max(len(a[-1]) for a in rows)],
)
Path('tasks16.tmp').write_text(json.dumps([rows, meta]))
print(meta['input'], len(rows), meta['sizes'])
