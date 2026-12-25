"""Replay fixed checkpoints and the update counts reached in the timed runs."""

import argparse
import gc
import json
import os
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from inputs import EVIDENCE, ROOT, verify
from train import LM, book, evaluate, training_windows
from pcar_common.runtime import capture_backward, wait_for_gpu


def trial(cfg, record, train, tests):
    t.manual_seed(record['seed'])
    with t.device('cuda'):
        net = LM(cfg['d'], cfg['depth'])
    opt = t.optim.AdamW(
        net.parameters(), lr=cfg['lr'], betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    stages = sorted(record['stages'].items(), key=lambda x: x[1]['step'])
    windows = training_windows(train, cfg, record, stages[-1][1]['step'])
    # The CUDA graph always reads the same allocation, including its warmups.
    buf = next(windows).clone()

    def backward():
        net.zero_grad(set_to_none=True)
        with t.autocast('cuda', dtype=t.bfloat16, cache_enabled=False):
            y = net(buf[:, :-1])
            loss = F.cross_entropy(y.flatten(0, 1), buf[:, 1:].reshape(-1), reduction='none').mean()
        loss.backward()
        return loss

    graph, loss = capture_backward(backward)
    step = 0
    out = {}
    for label, item in stages:
        target = item['step']
        while step < target:
            if step:
                buf.copy_(next(windows))
            graph.replay()
            norm = t.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.param_groups[0]['lr'] = cfg['lr'] * min(1.0, (step + 1) / 64.0)
            opt.step()
            step += 1
        if not t.isfinite(norm).item() or not t.isfinite(loss).item():
            raise ValueError('Training diverged')
        pred = np.asarray([evaluate(net, tests[i], cfg, windows=True) for i in cfg['books']])
        want = np.asarray([item['scores'][str(i)] for i in cfg['books']])
        if pred.shape != want.shape or not np.isfinite(pred).all():
            raise ValueError('Invalid evaluation')
        err = abs(pred - want)
        out[label] = dict(
            step=step,
            mean=float(pred.mean()),
            archive=float(want.mean()),
            max_abs=float(err.max()),
            within_1e_minus_6=int((err <= 1e-6).sum()),
            n=err.size,
            scores=pred.tolist(),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument(
        '--inputs', type=Path, default=Path(os.getenv('PCAR_INPUTS', ROOT.parent / 'inputs'))
    )
    parser.add_argument(
        '--seed',
        type=int,
        choices=[t['seed'] for s in EVIDENCE['suites'].values() for t in s['trials']],
    )
    args = parser.parse_args()
    inputs = verify(args.inputs)
    t.set_num_threads(1)
    t.cuda.set_stream(t.cuda.Stream())
    t.cuda.set_per_process_memory_fraction(0.14)
    train = t.cat([book(args.inputs, i, 'cuda') for i in EVIDENCE['training']])
    with args.output.open('x', encoding='utf-8') as log:

        def emit(data):
            print(json.dumps(data, allow_nan=False), file=log, flush=True)

        emit(
            dict(
                inputs=inputs,
                torch=t.__version__,
                numpy=np.__version__,
                device=t.cuda.get_device_name(),
                comparison='checkpoint counts only',
            )
        )
        for name, suite in EVIDENCE['suites'].items():
            cfg = suite['config']
            tests = {i: book(args.inputs, i, 'cuda') for i in cfg['books']}
            for rec in suite['trials']:
                if args.seed and rec['seed'] != args.seed:
                    continue
                wait_for_gpu(3600, 84, attempts=120, delay=1)
                result = trial(cfg, rec, train, tests)
                emit(dict(suite=name, seed=rec['seed'], results=result))
                print(
                    name,
                    rec['seed'],
                    [(k, round(v['mean'], 8), round(v['max_abs'], 8)) for k, v in result.items()],
                    flush=True,
                )
                gc.collect()
                t.cuda.empty_cache()
        emit(dict(complete=True))


if __name__ == '__main__':
    main()
