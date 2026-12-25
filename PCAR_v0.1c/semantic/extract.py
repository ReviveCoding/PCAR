import os

os.environ.update(
    OMP_NUM_THREADS='2',
    OPENBLAS_NUM_THREADS='1',
    MKL_NUM_THREADS='2',
    TOKENIZERS_PARALLELISM='false',
    TRANSFORMERS_OFFLINE='1',
    USE_TF='0',
    USE_FLAX='0',
)
import numpy as np, torch, json, time, os, sys, hashlib, re, string, resource
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer, T5ForConditionalGeneration

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def norm(x):
    return ''.join(c for c in x.casefold() if c.isalnum())


def ev(s):
    print(
        s,
        'elapsed',
        round(time.perf_counter() - T, 2),
        'MiB',
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        flush=True,
    )


T = time.perf_counter()
ev('start')
tok = AutoTokenizer.from_pretrained('model', local_files_only=True)
model = T5ForConditionalGeneration.from_pretrained(
    'model', local_files_only=True, use_safetensors=True
).eval()
ev(sum(x.numel() for x in model.parameters()))
pad = tok.pad_token_id
letters = 'ABCDEFGH'
ids = [tok.encode(c)[0] for c in letters]
assert all(tok.encode(c) == [i, 1] for c, i in zip(letters, ids))


def enc(txt):
    return tok.encode(txt, add_special_tokens=False)


def read(name):
    return pq.read_table('data/' + name + '.parquet', use_threads=False).to_pylist()


rng = np.random.default_rng(164481)
tasks = [
    'ARC-Easy_train',
    'OBQA_train',
    'ARC-Challenge_validation',
    'CSQA_validation',
    'QASC_validation',
]


# Random subsets of full answers, original order and a nonidentity rotation for every example.
def make(N, M):
    seen = set()
    drop = {}
    rows = []
    tokens = []
    title = enc('Answer with the letter of the correct option.')
    prefixes = [enc('(' + letter + ')') for letter in letters]
    suffix = enc('Answer:') + [1]
    for t, name in enumerate(tasks):
        data = read(name)
        n = 0
        drop[name] = 0
        for j in rng.permutation(len(data)):
            r = data[j]
            q = r.get('question', r.get('question_stem'))
            opts = r['choices']['text']
            ls = r['choices']['label']
            k = len(opts)
            if k != [4, 4, 4, 5, 8][t] or r['answerKey'] not in ls:
                drop[name] += 1
                continue
            key = norm(q)
            if key in seen:
                drop[name] += 1
                continue
            label = ls.index(r['answerKey'])
            shift = int(rng.integers(1, k))
            views = []
            # Both views contain the same separately tokenized text fragments.
            qa = enc(q)
            bodies = [enc(text) for text in opts]
            if not all(bodies):
                drop[name] += 1
                continue
            for a in [0, shift]:
                perm = np.roll(np.arange(k), a)
                x = title + qa
                seg = [-2] * len(title) + [-1] * len(qa)
                for l, o in enumerate(perm):
                    pref = prefixes[l]
                    body = bodies[o]
                    x += pref + body
                    seg += [-2] * len(pref) + [int(o)] * len(body)
                x += suffix
                seg += [-2] * (len(x) - len(seg))
                views.append((x, seg, perm.tolist()))
            if len(x) > 184:
                drop[name] += 1
                continue
            seen.add(key)
            part = 'test' if t >= 2 else ('train' if n < N else 'dev')
            rows.append([name, str(r['id']), part, k, label, shift, sha(key.encode())])
            tokens.extend(
                (len(x), len(rows) - 1, h, x, seg, order) for h, (x, seg, order) in enumerate(views)
            )
            n += 1
            if n == (N + M if t < 2 else N):
                break
    return rows, tokens, drop


@torch.inference_mode()
def extract(N, M):
    rows, inputs, drop = make(N, M)
    R = len(rows)
    score = np.zeros((R, 2, 8), 'f')
    unrestricted = np.zeros((R, 2), 'i')
    features = np.zeros((R, 2, 9, 768), dtype=np.float16)
    order = np.full((R, 2, 8), -1, dtype=int)
    ids_hash = sha(json.dumps(inputs).encode())
    print(
        'q', R, 'inputs', len(inputs), 'drop', drop, 'tokens', sum(s[0] for s in inputs), flush=True
    )
    Path('items.json').write_text(
        json.dumps(dict(rows=rows, inputs_sha=ids_hash, drop=drop), indent=1)
    )
    inputs.sort()
    # Work in sorted batches, no truncation or gold-dependent sampling
    for i in range(0, len(inputs), 12):
        b = inputs[i : i + 12]
        L = b[-1][0]
        x = torch.zeros((len(b), L), dtype=torch.long)
        for u, (l, _, _, tokids, _, _) in enumerate(b):
            x[u, :l] = torch.tensor(tokids)
        y = model(
            input_ids=x, attention_mask=x.ne(0), decoder_input_ids=x[:, :1] * 0, use_cache=False
        )
        for u, (l, j, h, _, seg, perm) in enumerate(b):
            k = len(perm)
            logits = y.logits[u, 0]
            score[j, h, perm] = logits[ids[:k]].numpy()
            unrestricted[j, h] = int(logits.argmax())
            order[j, h, :k] = perm
            S = torch.as_tensor(seg)
            for g in range(-1, k):
                features[j, h, 1 + g] = y.encoder_last_hidden_state[u, :l][S == g].mean(0).numpy()
        if i % 120 == 0 or i < 25:
            ev(('batch', i, L))
    np.savez_compressed(
        'vectors.npz', score=score, features=features, order=order, unrestricted=unrestricted
    )
    ev('end')


if __name__ == '__main__' and len(sys.argv) > 1:
    extract(int(sys.argv[1]), int(sys.argv[2]))
