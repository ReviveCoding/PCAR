from model import *
import sys

plan = dict(
    seeds=[16501, 16507, 16511, 16517],
    modes=['center', 'raw', 'square', 'static', 'overwrite', 'modal'],
    steps=480,
    batch=32,
    n=128,
    events=8,
    pairN=256,
    extrapolationN=128,
    mixture=['train', 'order', 'train', 'fresh'],
    eval_seed=17833,
    extra_seed=78161,
)


def chain(g, N, n):
    # Every key occurs four times with independently sampled neighbors.
    pos0 = np.arange(4, n - 5, 7)
    k = np.tile(np.arange(1, 17), 4)
    pos = np.sort(pos0[g.random((N, len(pos0))).argsort(1)[:, :64]], axis=1)
    key = k[g.random((N, 64)).argsort(1)]
    l = g.integers(0, 8, key.shape)
    r = (l + g.integers(1, 8, key.shape)) % 8
    x = np.zeros((N, n), dtype=np.int64)
    i = np.arange(N)
    x[i[:, None], pos] = key
    x[i[:, None], pos - 1] = 17 + l
    x[i[:, None], pos + 1] = 17 + r
    side = g.integers(0, 2, N)
    q = g.integers(1, 17, N)
    x[:, -1] = 24 + q + 16 * side
    ind = 63 - (key[:, ::-1] == q[:, None]).argmax(1)
    at = pos[i, ind]
    z = x.copy()
    z[i, at - 1], z[i, at + 1] = x[i, at + 1], x[i, at - 1]
    a = x[i, at + 2 * side - 1] - 17
    b = z[i, at + 2 * side - 1] - 17
    return t.from_numpy(np.r_[x, z]), t.from_numpy(np.r_[a, b])


def cases():
    g = np.random.default_rng(plan['eval_seed'])
    h = np.random.default_rng(plan['extra_seed'])
    for n in (128, 512, 4096):
        for tag, m in [('copy', 1), ('far', 8), ('latest', 8), ('noise', 8)]:
            yield n, tag, *make(g, 256, n, m, tag, True)
        for tag in ('order', 'fresh', 'dense'):
            yield n, tag, *make(h, 128, n, 16 if tag == 'dense' else 8, tag, True)
        if n > 128:
            yield n, 'chain', *chain(h, 128, n)


def compress(x):
    b, n = x.shape
    a = x[:, :-1].numpy()
    # Run lengths count consecutive identical triples.
    br = a[:, 1:] != a[:, :-1]
    change = br[:, :-2] | br[:, 1:-1] | br[:, 2:]
    row, idx = np.where(np.c_[np.ones(b, dtype=bool), change])
    counts = np.bincount(row)
    slot = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
    last = np.r_[idx[1:], n - 3]
    last[last == 0] = n - 3
    at = np.zeros((b, counts.max()), dtype=np.int64)
    w = np.zeros_like(at)
    at[row, slot] = idx
    w[row, slot] = last - idx
    assert (w.sum(1) == n - 3).all()
    return (
        x[:, -1],
        x.gather(1, t.from_numpy(at + 1)),
        [x.gather(1, t.from_numpy(at + i)) for i in (0, 2)],
        t.from_numpy(w[:, :, None]).float(),
        x,
    )


@t.no_grad()
def predict(net, args, mode=None):
    iq, ik, ih, m, x = args
    mode = mode or net.mode
    q = net.q(iq).view(len(iq), 2, -1)
    k = net.k(ik)
    v = [net.v(h) for h in ih]
    if mode == 'modal':
        hist = t.zeros(len(x), 57, dtype=t.long)
        hist.scatter_add_(1, x[:, :-1], t.ones_like(x[:, :-1]))
        base = hist.argmax(1, keepdims=True)
        pivot = net.v(base)
        k = k - net.k(base)
        v = [w - pivot for w in v]
    centered = mode not in ('raw', 'modal', 'overwrite')
    if centered:
        count = m.sum(1, keepdim=True)

    def center(u):
        return u - (u * m).sum(1, keepdim=True) / count

    s = F.softshrink(k, lambd=0.12)
    if mode == 'static':
        # With decay disabled each run contributes exactly its multiplicity.
        keep = m
    else:
        a = 3 * s.square()
        weight = a * m
        future = t.cumsum(weight.flip(1), 1).flip(1) - weight
        decay = t.expm1(-a)
        geom = t.where(a > 0, t.expm1(-weight) / decay, m)
        keep = geom * (-future).exp()
    u = -decay if mode == 'overwrite' else center(s) if centered else s
    # Both value channels share the same query-independent accumulation.
    if mode == 'square':
        square_sum = (keep * u.square()).sum(1)[:, :, None]
    else:
        write = (keep * u).transpose(1, 2)
    ans = 0.0
    for j, h in enumerate(v):
        w = center(h) if centered else h
        if mode == 'square':
            M = 0.5 * (square_sum + t.bmm(keep.transpose(1, 2), w.square()))
        else:
            M = t.bmm(write, w)
        ans += t.bmm(q[:, j : j + 1], M)[:, 0]
    return ans


def run(mode, seed, dataset):
    net, cpu, loss = fit(mode, seed)
    out = []
    with t.no_grad():
        k = F.softshrink(net.k.weight, lambd=0.12)
        r = 1 - (-3 * k.square()).exp()
        stat = {
            key: dict(
                active=float((v > 0).float().mean()), mean=float(v.mean()), maximum=float(v.max())
            )
            for key, v in [('background', r[:1]), ('key', r[1:17]), ('value', r[17:25])]
        }
        for n, tag, x, y, args in dataset:
            z = t.cat([predict(net, a) for a in args])
            assert t.isfinite(z).all()
            baseline = net(x[:4])
            err = (baseline - z[:4]).abs().max().item()
            check = int((baseline.argmax(1) != z[:4].argmax(1)).sum())
            p = z.argmax(1)
            aa, bb = (p == y).chunk(2)
            a, b = p.chunk(2)
            out.append(
                dict(
                    n=n,
                    kind=tag,
                    acc=float((p == y).float().mean()),
                    both=float((aa & bb).float().mean()),
                    switched=float((a != b).float().mean()),
                    nll=float(F.cross_entropy(z, y)),
                    p=p.tolist(),
                    y=y.tolist(),
                    compression_error=err,
                    compression_argdiff=check,
                )
            )
            if mode == 'center':
                if tag in ('latest', 'order', 'far', 'fresh', 'chain'):
                    p0 = t.cat([predict(net, a, 'static') for a in args]).argmax(1)
                    out[-1]['cut'] = float((p0 == y).float().mean())
    return dict(
        seed=seed,
        mode=mode,
        cpu=cpu,
        params=sum(p.numel() for p in net.parameters()),
        loss=loss,
        gate=stat,
        rows=out,
    )


if __name__ == '__main__':
    (root / 'plan.json').write_text(
        json.dumps(
            dict(
                **plan,
                hashes={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [root / f for f in ('bench.py', 'model.py', 'data.py')]
                },
            ),
            indent=2,
        )
    )
    dataset = []
    for n, tag, x, y in cases():
        assert (x.chunk(2)[0][:, -1] == x.chunk(2)[1][:, -1]).all() and (
            y.chunk(2)[0] != y.chunk(2)[1]
        ).all()
        dataset.append((n, tag, x, y, [compress(a) for a in x.split(32)]))
    with (root / 'results.jsonl').open('w') as f:
        for seed in plan['seeds']:
            for mode in np.random.default_rng(seed).permutation(plan['modes']):
                start = time.monotonic()
                r = run(mode, seed, dataset)
                f.write(json.dumps(r) + '\n')
                f.flush()
                print(
                    mode,
                    seed,
                    round(time.monotonic() - start, 2),
                    round(r['loss'], 3),
                    np.round([row['acc'] for row in r['rows'] if row['n'] == 4096], 4),
                    flush=True,
                )
