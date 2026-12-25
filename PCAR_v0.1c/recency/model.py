from data import *


class Memory(t.nn.Module):
    def __init__(self, mode):
        super().__init__()
        d = 24
        self.mode = mode
        for k, f in [('q', d * 2), ('k', d), ('v', 8)]:
            setattr(self, k, t.nn.Embedding(57, f))
            t.nn.init.normal_(getattr(self, k).weight, std=0.2)

    def forward(self, x):
        q = self.q(x[:, -1]).reshape(len(x), 2, -1)
        k = self.k(x[:, 1:-2])
        v = self.v(x[:, :-1])
        mode = self.mode
        if mode == 'modal':
            hist = t.zeros(len(x), 57, dtype=t.long)
            hist.scatter_add_(1, x[:, :-1], t.ones_like(x[:, :-1]))
            base = hist.argmax(1, keepdims=True)
            k = k - self.k(base)
            v = v - self.v(base)
        # Same 24-D embedding supplies the write vector and the row-wise decay.
        s = F.softshrink(k, lambd=0.12)
        # Static is the no-decay ablation. A full prefix tensor would be discarded.
        if mode != 'static':
            a = 3 * s.square()
            prefix = t.cumsum(a, dim=1)
            keep = (prefix - prefix[:, -1:]).exp()
        if mode == 'overwrite':
            u = -t.expm1(-a)
        elif mode in ('raw', 'modal'):
            u = s
        else:
            u = s - s.mean(1, keepdims=True)
        ans = 0.0
        for j, h in enumerate((v[:, :-2], v[:, 2:])):
            w = h if mode in ('raw', 'modal', 'overwrite') else h - h.mean(1, keepdims=True)
            if mode == 'square':
                M = 0.5 * (
                    (keep * u.square()).sum(1)[:, :, None] + t.bmm(keep.transpose(1, 2), w.square())
                )
            else:
                M = t.bmm((u if mode == 'static' else keep * u).transpose(1, 2), w)
            ans = ans + t.bmm(q[:, j : j + 1], M)[:, 0]
        return ans


def fit(mode, seed, steps=480):
    t.manual_seed(seed)
    net = Memory(mode)
    o = t.optim.AdamW(net.parameters(), lr=0.02, weight_decay=0.001, foreach=True)
    g = np.random.default_rng(seed + 31)
    start = time.process_time()
    losses = []
    for j in range(steps):
        kind = ('train', 'order', 'train', 'fresh')[j % 4]
        x, y = make(g, 32, 128, 8, kind, False)
        o.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        o.step()
        losses.append(loss.item())
    return net, time.process_time() - start, np.mean(losses[-50:])


if __name__ == '__main__':
    for m in ['center', 'raw', 'overwrite', 'modal', 'square', 'static']:
        f, sec, l = fit(m, 4551)
        with t.no_grad():
            a = []
            for n in [128, 4096]:
                for kind in ['far', 'latest', 'noise', 'order', 'fresh']:
                    x, y = make(np.random.default_rng(3411), 48, n, 8, kind, True)
                    p = t.cat([f(b) for b in x.split(16)])
                    a.append(float((p.argmax(1) == y).float().mean()))
            print(m, round(sec, 2), round(l, 3), np.round(a, 3), flush=True)
