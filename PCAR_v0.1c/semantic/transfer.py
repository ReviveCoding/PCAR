"""Evaluate the NQ-Open readout on SQuAD without refitting."""

from gen import *


def run_transfer():
    src = read('SQuAD')
    coeff = torch.tensor(np.load('nqcoef.npz')['coeff'])
    mf = json.loads(Path('nq.json').read_text())
    forbidden = set()
    for name, key in [('NQ_train', 'fit_ids'), ('NQ_open', 'test_ids')]:
        D = read(name)
        for j in mf[key]:
            forbidden.add(norm(D[j]['question']))
    contexts = set()
    chosen = []
    items = []
    for j in np.random.default_rng(164609).permutation(len(src)):
        a = src[j]
        q = a['question']
        text = 'Context: ' + a['context'] + ' Question: ' + q
        if norm(q) in forbidden or a['context'] in contexts or len(enc(text)) > 100:
            continue
        chosen.append((int(j), text, a['answers']['text']))
        items.append(
            [int(j), a['id'], sha(a['title'].encode()), sha(a['context'].encode()), len(enc(text))]
        )
        contexts.add(a['context'])
        forbidden.add(norm(q))
        if len(chosen) == 64:
            break
    ev(('SQuAD sample', len(chosen)))
    Path('squad_ids.json').write_text(
        json.dumps(dict(rows=items, coeff=sha(Path('nqcoef.npz').read_bytes()), arms=mf['arms']))
    )
    n = len(chosen)
    saved = Path('squad_scores.jsonl')
    resume = (
        [x[0] for l in saved.read_text().splitlines() for x in json.loads(l)['rows']]
        if saved.exists()
        else []
    )
    assert resume == [z[0] for z in chosen[: len(resume)]]
    with open('squad_scores.jsonl', 'a') as f:
        for i in range(len(resume), n, 4):
            batch = chosen[i : i + 4]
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
            ev(('squad_gen', i, sec))


if __name__ == '__main__':
    run_transfer()
