"""Measure variation across repeated BF16 attention backward passes."""

import os

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json
import torch as t
from torch.nn import functional as F
from lm16 import check


def repeated(length, deterministic):
    t.use_deterministic_algorithms(deterministic)
    t.manual_seed(16301)
    src = t.randn(1, 512, 3, 10, 64, device='cuda', dtype=t.bfloat16)
    qkv = src.permute(2, 0, 3, 1, 4).unbind(0)
    q, k, v = [a.detach().requires_grad_() for a in qkv]
    direction = t.randn_like(q)

    def measure():
        if length == 512:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(
                *[a.reshape(-1, 1, 128, 64) for a in (q, k, v)], is_causal=True
            ).view_as(q)
        return [y.detach(), *t.autograd.grad(y, (q, k, v), direction)]

    ref = measure()
    diffs = [
        [float((a.float() - b.float()).abs().max()) for a, b in zip(ref, measure())]
        for _ in range(11)
    ]
    return dict(
        width=length,
        deterministic=deterministic,
        repetitions=12,
        changed=[sum(x != 0 for x in col) for col in zip(*diffs)],
        max_abs=[max(col) for col in zip(*diffs)],
    )


if __name__ == '__main__':
    t.set_num_threads(1)
    check(3600)
    print(
        json.dumps(
            dict(
                torch=t.__version__,
                order=['output', 'dq', 'dk', 'dv'],
                checks=[repeated(w, d) for d in [False, True] for w in [128, 512]],
            )
        )
    )
