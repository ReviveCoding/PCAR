from analyze import *

info = json.loads(Path('squad_ids.json').read_text())
rows = [
    a
    for line in Path('squad_scores.jsonl').read_text().splitlines()
    for a in json.loads(line)['rows']
]
assert [x[0] for x in rows] == [x[0] for x in info['rows']]
titles = [x[2] for x in info['rows']]
items, groups = np.unique(titles, return_inverse=True)
k = len(items)
a = {}
m = []
p = []
for method in ['frozen', 'cross', 'linear', 'square']:
    a[method] = np.array(
        [
            [
                [row[j][0] * 100, row[j][1] * 100, (row[j][2] != row[0][2]) * 100, row[j][3]]
                for _, row in rows
            ]
            for j, (v, s) in enumerate(info['arms'])
            if method == v
        ]
    )
    m.append([method, len(rows), k, *a[method].mean((0, 1))])
for ref in ['frozen', 'square', 'linear']:
    d = a['cross'] - a[ref]
    rng = np.random.default_rng(1666)
    b = 6000
    w = rng.multinomial(k, [1 / k] * k, b)[:, groups]
    w = w / w.sum(1, keepdims=True)
    s = rng.multinomial(3, [1 / 3] * 3, b) / 3
    q = np.einsum('bs,bn,snm->bm', s, w, d, optimize=True)
    for j, col in enumerate(['EM', 'F1', 'changed', 'tokens']):
        p.append([ref, col, d[:, :, j].mean(), *np.quantile(q[:, j], [0.025, 0.975])])
write('squad', m, 'method n titles EM F1 changed_sequence_pct length')
write('squad_delta', p, 'reference metric diff lo hi')
