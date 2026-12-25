# Matching uses labels, lengths and overlap only for the offline comparison.
import sys, json, re, hashlib
from pathlib import Path
from inputs import find_input
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(str(Path(sys.argv[1]) / 'tokenizer.json'))
a = json.loads(find_input('tasks16.tmp').read_text())[0][1280:]
to_set = lambda x: set(re.findall(r"\w+", x.lower()))


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:18]


with Path('profile16.jsonl').open('x') as out:
    for name, idx, y, ids in a[::2]:
        s = tokenizer.decode(ids, skip_special_tokens=False).rsplit('<|im_start|>user\n', 1)[1]
        prompt, opts = s.rsplit('\nA. ', 1)
        positive = y ^ int(opts.startswith('Yes'))
        if name in ('test_paws', 'test_mrpc', 'test_qnli'):
            prompt = prompt.rsplit('\n', 1)[0]
        a, b = prompt.rsplit('\n', 1)
        if name == 'test_qnli':
            b = b.removeprefix('Question: ')
        u, v = to_set(a), to_set(b)
        d = dict(
            tag=name,
            idx=idx,
            positive=positive,
            n=len(ids),
            left=len(tokenizer.encode(a, add_special_tokens=False).ids),
            right=len(tokenizer.encode(b, add_special_tokens=False).ids),
            overlap=len(u & v) / max(1, len(u | v)),
            context=digest(a),
            pair=digest(a + b),
        )
        out.write(json.dumps(d, separators=(',', ':')) + '\n')
