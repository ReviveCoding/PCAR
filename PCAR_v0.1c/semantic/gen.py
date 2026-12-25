"""Greedy decoding on NQ-Open with a low-dimensional FLAN-T5 residual."""

from extract import *
import torch.nn.functional as F
from collections import Counter
from math import sqrt
import gc

Path('cache').mkdir(exist_ok=True)
rng = np.random.default_rng(164559)
torch.set_grad_enabled(False)
W = model.lm_head.weight.detach()
assert not model.config.tie_word_embeddings
M = 768
assert W.shape[1] == M
seeds = [16701, 16703, 16709]
arms = ['cross', 'square', 'linear']


def clean(x):
    s = re.sub(
        r'\b(a|an|the)\b', ' ', x.lower().translate(str.maketrans('', '', string.punctuation))
    )
    return ' '.join(s.split())


def f1(x, t):
    a, b = clean(x).split(), clean(t).split()
    if not a or not b:
        return float(a == b)
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


prefix = enc('Answer the question briefly. Question:')
suffix = enc('Answer:') + [1]


def rows():
    te = read('NQ_open')
    chosen = set()
    evals = []
    for j in rng.permutation(len(te)):
        q = te[j]['question']
        u = enc(q)
        if len(u) > 52 or norm(q) in chosen:
            continue
        evals.append((int(j), q, te[j]['answer']))
        chosen.add(norm(q))
        if len(evals) == 160:
            break
    banned = {norm(a['question']) for a in te}
    tr = read('NQ_train')
    fit = []
    for j in rng.permutation(len(tr)):
        r = tr[j]
        q = r['question']
        u = enc(q)
        if len(u) > 52 or norm(q) in banned or not r['answer']:
            continue
        if len(enc(r['answer'][0])) > 11:
            continue
        fit.append((int(j), q, r['answer']))
        banned.add(norm(q))
        if len(fit) == 320:
            break
    return fit, evals


def encoder(b):
    text = [prefix + enc(x[1]) + suffix for x in b]
    X = torch.nn.utils.rnn.pad_sequence(list(map(torch.tensor, text)), batch_first=True)
    mask = X.ne(0)
    H = model.encoder(input_ids=X, attention_mask=mask).last_hidden_state
    p = H[:, : len(prefix)].mean(1)
    q = torch.stack([h[len(prefix) : len(t) - len(suffix)].mean(0) for h, t in zip(H, text)])
    return H, mask, q, p


def collect(train):
    rec = []
    for i in range(0, len(train), 16):
        b = train[i : i + 16]
        H, mask, q, p = encoder(b)
        y = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(enc(r[2][0]) + [1]) for r in b], batch_first=True
        )
        hid = model.decoder(
            input_ids=F.pad(y[:, :-1], (1, 0)),
            encoder_hidden_states=H,
            encoder_attention_mask=mask,
            use_cache=False,
        ).last_hidden_state
        a, t = y.nonzero(as_tuple=True)
        z = hid[a, t]
        label = y[a, t]
        logits = F.linear(z, W)
        # 32 highest-scoring non-targets plus one true target, used for optimization only.
        logits[torch.arange(len(label)), label] = -torch.inf
        idx = torch.cat([label[:, None], logits.topk(32, dim=1).indices], 1)
        rec.append((z, q[a], p[a], idx, a + i))
        if i % 64 == 0:
            ev(('collect', i))
    return tuple(torch.cat(s) for s in zip(*rec))


def normR(x):
    return F.normalize(x, dim=-1) * sqrt(M)


def feature(a, z, q, p):
    u = normR(q - p)
    v = normR(z - q)
    if a == 'cross':
        x = ((u + v) ** 2 - (u - v) ** 2) / 4
    elif a == 'square':
        x = ((u + v) ** 2 + (u - v) ** 2) / 4
    else:
        x = (u + v) * 0.5
    return F.normalize(x, dim=-1)


def train(r):
    z, q, p, idx, who = r
    trainids = torch.where(who < 256)[0]
    dev = torch.where(who >= 256)[0]
    results = []
    coeff = []
    for s in seeds:
        seq = np.random.default_rng(s).choice(trainids.numpy(), (64, 48), replace=True)
        for a in arms:
            start = time.perf_counter()
            X = feature(a, z, q, p)
            par = torch.zeros(M, requires_grad=True)
            opt = torch.optim.AdamW([par], lr=0.05, weight_decay=0.01)

            def cost(j):
                logits = torch.einsum('bcd,bd->bc', W[idx[j]], z[j] + X[j] * par.tanh())
                return F.cross_entropy(logits, torch.zeros(len(j), dtype=torch.long))

            for i, b in enumerate(seq):
                with torch.enable_grad():
                    opt.zero_grad(set_to_none=True)
                    loss = cost(b)
                    loss.backward()
                    opt.step()
            sec = time.perf_counter() - start
            # Held-out surrogate loss is a reporting metric.
            val = float(cost(dev))
            results.append([s, a, sec, val])
            coeff.append(par.tanh().detach().clone())
            ev(('fit', s, a, round(sec, 3), val))
    return torch.stack(coeff), results


def greedy(b, coefs):
    H, mask, q, p = encoder(b)
    B = len(b)
    A = 1 + len(coefs)
    H = H.repeat(A, 1, 1)
    mask = mask.repeat(A, 1)
    generated = torch.zeros((A * B, 1), dtype=torch.long)
    cache = None
    finished = torch.zeros(A * B, dtype=torch.bool)
    for t in range(12):
        y = model.decoder(
            input_ids=generated[:, -1:],
            encoder_hidden_states=H,
            encoder_attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
        )
        cache = y.past_key_values
        z = y.last_hidden_state[:, -1].reshape(A, B, M)
        o = [z[0]]
        for j, c in enumerate(coefs):
            o.append(z[j + 1] + feature(arms[j % 3], z[j + 1], q, p) * c)
        nexttoken = F.linear(torch.cat(o, 0), W).argmax(1)
        nexttoken[finished] = 0
        finished |= nexttoken.eq(1)
        generated = torch.cat([generated, nexttoken[:, None]], 1)
        if finished.all():
            break
    preds = tok.batch_decode(generated[:, 1:].tolist(), skip_special_tokens=True)
    return np.array(preds).reshape(A, B), generated[:, 1:].view(A, B, -1).tolist()


def run():
    tr, te = rows()
    ev(('examples', len(tr), len(te)))
    r = collect(tr)
    coeff, results = train(r)
    names = [['frozen', 0]] + [[a, s] for s in seeds for a in arms]
    np.savez_compressed('nqcoef.npz', coeff=coeff.numpy())
    manifest = dict(
        fit_ids=[r[0] for r in tr],
        test_ids=[r[0] for r in te],
        arms=names,
        fit_log=results,
        seeds=seeds,
    )
    Path('nq.json').write_text(json.dumps(manifest))
    with open('nq_scores.jsonl', 'w') as f:
        for i in range(0, len(te), 8):
            batch = te[i : i + 8]
            t = time.perf_counter()
            ans, ids = greedy(batch, coeff)
            sec = time.perf_counter() - t
            data = []
            for j, (key, q, aliases) in enumerate(batch):

                def score(x):
                    return [
                        int(any(clean(x) == clean(a) for a in aliases)),
                        max(f1(x, a) for a in aliases),
                        sha(str(x).encode()),
                        len(enc(str(x))),
                    ]

                data.append([key, [score(x) for x in ans[:, j]]])
            f.write(json.dumps(dict(rows=data, sec=sec)) + '\n')
            f.flush()
            ev(('gen', i, sec))


if __name__ == '__main__':
    run()
