"""Fit each correction on the same frozen byte model and score eight held-out books."""

import lm16 as core
from lm16 import t, F, sys, Path, PCAR, check, sync, json, hashlib, gc, np, log


def prepare(seed):
    t.manual_seed(seed)
    with t.device('cuda'):
        m = PCAR(640, 25).setup('0/center')
    for l in m.layers:
        if hasattr(l, 'gamma'):
            l.gamma.data.zero_()
    return m


def run(seed):
    check(8350)
    t.cuda.reset_peak_memory_stats()
    m = prepare(seed)

    def loss(x, cut):
        with t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
            y = m(x[:, :-1], 0, cut)
            return (
                F.cross_entropy(y.flatten(0, 1), x[:, 1:].reshape(-1), reduction='none')
                .view(len(x), -1)
                .mean(1)
            )

    @t.no_grad()
    def assess(cut=False):
        a = t.cat([loss(x, cut) for x in test.split(8)])
        return a.view(len(P['test']), -1).mean(1).cpu().tolist()

    @t.no_grad()
    def bench(cut):
        ret = {}
        for k in [128, 512, 4096]:
            a = train[None, :k]

            def run1():
                with t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
                    return m(a, 0, cut)

            for _ in range(2):
                initial = run1()
            sync()
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph, stream=t.cuda.current_stream()):
                fin = run1()
            graph.replay()
            assert t.allclose(initial, fin, rtol=0.01, atol=0.01)
            times = []
            for _ in range(7):
                start = sync()
                for i in range(4):
                    graph.replay()
                times.append((sync() - start) * 250)
            ret[k] = times
            del graph, fin, initial
        return ret

    starts = np.random.default_rng(seed).integers(0, len(train) - 512, 1800)
    # Only the first 160 base and 64 branch updates are ever read.
    xs = core.ReplayWindows(train, starts[:224, None])[:]

    def fit(cut):
        steps = 160 if cut else 64
        params = [a for a in m.parameters() if a.requires_grad]
        opt = t.optim.AdamW(
            params, lr=0.00045 if cut else 0.015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        buf = xs[0].clone()

        def back():
            m.zero_grad(set_to_none=True)
            a = loss(buf, cut).mean()
            a.backward()
            return a

        g, j = core.capture_backward(back, 0.02)
        tm = 0.0
        vals = []
        for i in range(steps):
            if i % 32 == 0:
                check(3800)
            if i % 4 == 0:
                st = sync()
            buf.copy_(xs[i if cut else i + 160])
            g.replay()
            t.nn.utils.clip_grad_norm_(params, 2.0)
            opt.param_groups[0]['lr'] = 0.00045 * min(1.0, (i + 1) / 64) if cut else 0.015
            opt.step()
            if i % 4 == 3:
                tm += sync() - st
            if i % 32 == 31:
                vals.append(float(j.detach()))
        return tm, vals

    base_time, train_loss = fit(True)
    base = assess(True)
    m.zero_grad(set_to_none=True)
    for k, v in m.named_parameters():
        v.requires_grad_('gamma' in k)
    pars = [v for v in m.parameters() if v.requires_grad]
    assert sum(v.numel() for v in pars) == 3840
    for arm in np.random.default_rng(seed).permutation(P['arms']).tolist():
        check(4150)
        m.mode = arm
        for v in pars:
            v.data.zero_()
        before = assess(arm == 'none')
        assert np.allclose(base, before, atol=1e-6)
        tm, vals = fit(False) if arm != 'none' else (0, [])
        y = assess(arm == 'none')
        assert np.allclose(assess(True), base, atol=1e-6)
        delay = bench(arm == 'none')
        log(
            tag='branch',
            arm=arm,
            seed=seed,
            base_time=base_time,
            base_train=train_loss,
            secs=tm,
            train=vals,
            y=y,
            base=base,
            lat=delay,
            peak=t.cuda.max_memory_allocated(),
            loss=float(np.mean(y)),
        )
        gc.collect()
        t.cuda.empty_cache()


if __name__ == '__main__':
    t.set_num_threads(1)
    check(8600)
    t.cuda.set_per_process_memory_fraction(0.36)
    t.cuda.set_stream(t.cuda.Stream())
    P = dict(
        train=[1661, 2701, 1342],
        test=[21968, 2801, 2248, 1286, 22381, 2226, 3176, 26998],
        arms=['none', 'center', 'energy', 'v15', 'diff'],
        seeds=[16801, 16811, 16823, 16829],
    )
    core.outfile = Path('freeze16.jsonl')
    if core.outfile.exists():
        raise FileExistsError
    core.hashes = {}
    train = t.cat([core.get(i) for i in P['train']])
    test = t.cat(
        [
            b[
                t.linspace(0, len(b) - 513, 8, device='cuda').long()[:, None]
                + t.arange(513, device='cuda')
            ]
            for b in (core.get(i) for i in P['test'])
        ]
    )
    log(
        tag='setup',
        plan=P,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        hashes=core.hashes,
    )
    for seed in P['seeds']:
        run(seed)
        gc.collect()
        t.cuda.empty_cache()
    log(tag='end')
