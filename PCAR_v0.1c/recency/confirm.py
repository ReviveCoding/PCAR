"""Compare three controls on held-out chains of length 512 and 4096."""

from bench import *

cohort = dict(
    seeds=[18001, 18007, 18011, 18017, 18019, 18023, 18031, 18041],
    modes=['center', 'raw', 'overwrite', 'modal'],
    seed=94021,
    pairs=512,
    endpoint='mean accuracy on chain at n=512 and n=4096',
    inference='paired sign randomization on training seeds, two-sided, Holm over 3 contrasts',
    auxiliary='n=4096, 128 pairs each for copy, far, latest, noise. No tuning',
)


def new_cases():
    g = np.random.default_rng(cohort['seed'])
    for n in [512, 4096]:
        yield n, 'chain', *chain(g, cohort['pairs'], n)
    for tag in ('copy', 'far', 'latest', 'noise'):
        yield 4096, tag, *make(g, 128, 4096, 1 if tag == 'copy' else 8, tag, True)


if __name__ == '__main__':
    info = dict(**cohort, sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root / 'confirm_plan.json').write_text(json.dumps(info, indent=2))
    data = []
    for n, tag, x, y in new_cases():
        data.append((n, tag, x, y, [compress(a) for a in x.split(32)]))
    with (root / 'confirm.jsonl').open('w') as f:
        for seed in cohort['seeds']:
            for mode in np.random.default_rng(seed).permutation(cohort['modes']):
                start = time.monotonic()
                r = run(mode, seed, data)
                f.write(json.dumps(r) + '\n')
                f.flush()
                print(
                    seed,
                    mode,
                    round(time.monotonic() - start, 2),
                    np.round([row['acc'] for row in r['rows']], 4),
                    flush=True,
                )
