"""Evaluate a decay model trained only on single writes."""

from bench import *
import model


def unique(g, N, n, m, kind, paired):
    assert not paired
    return make(g, N, n, m, 'train', False)


if __name__ == '__main__':
    data = []
    for n, tag, x, y in cases():
        data.append((n, tag, x, y, [compress(a) for a in x.split(32)]))
    model.make = unique
    with (root / 'transfer.jsonl').open('w') as f:
        for seed in plan['seeds']:
            r = run('center', seed, data)
            f.write(json.dumps(r) + '\n')
            f.flush()
            print(
                seed, np.round([row['acc'] for row in r['rows'] if row['n'] == 4096], 4), flush=True
            )
