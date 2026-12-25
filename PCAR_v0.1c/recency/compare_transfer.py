from summarize import *


def rows(fn):
    return {
        a['seed']: a['rows']
        for a in map(json.loads, (R / fn).read_text().splitlines())
        if a['mode'] == 'center'
    }


mixed = rows('results.jsonl')
single = rows('transfer.jsonl')
assert mixed.keys() == single.keys() and len(mixed) == 4
out = []
for i, r in enumerate(next(iter(mixed.values()))):
    for v in single.values():
        assert np.array_equal(r['y'], v[i]['y'])
    a, b = [np.mean([p[i]['acc'] for p in d.values()]) for d in [single, mixed]]
    out.append(dict(n=r['n'], kind=r['kind'], unique=a, mixed=b, delta=b - a))
dump('transfer_summary', out)
