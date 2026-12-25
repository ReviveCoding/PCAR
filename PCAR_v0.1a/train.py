"""Fixed-step PCAR v0.1a byte LM training and evaluation on verified raw book files."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pcar import LM
from inputs import EVIDENCE, offsets, validated
from pcar_common.books import body_tensor
from pcar_common.runtime import ReplayWindows

HERE = Path(__file__).resolve().parent


def book(root, number, device):
    raw, _ = validated(root, number)
    return body_tensor(raw, device)


def training_windows(data, cfg, trial, steps):
    """Check every historical offset, then gather at most 64 updates at a time."""
    if not 1 <= steps <= cfg['steps']:
        raise ValueError('Invalid update count')
    starts = offsets(len(data), cfg, trial)
    windows = ReplayWindows(data, starts[:steps], cfg['seq'] + 1)
    for i in range(0, steps, 64):
        yield from windows[i : i + 64].unbind()


def fit(model, data, cfg, trial, steps):
    device = data.device
    cuda = device.type == 'cuda'
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg['lr'], betas=(0.9, 0.95), weight_decay=0.01, fused=cuda
    )
    model.train()
    for i, x in enumerate(training_windows(data, cfg, trial, steps)):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda, cache_enabled=False):
            pred = model(x[:, :-1])
            loss = F.cross_entropy(pred.flatten(0, 1), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.param_groups[0]['lr'] = cfg['lr'] * min(1.0, (i + 1) / 64.0)
        opt.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, cfg, *, windows=False):
    model.eval()
    d = data.device
    start = torch.linspace(0, len(data) - cfg['seq'] - 1, cfg['windows'], device=d).long()
    ids = start[:, None] + torch.arange(cfg['seq'] + 1, device=d)
    losses = []
    for part in data[ids].split(8):
        with torch.autocast(
            'cuda', dtype=torch.bfloat16, enabled=d.type == 'cuda', cache_enabled=False
        ):
            pred = model(part[:, :-1])
            ce = F.cross_entropy(pred.flatten(0, 1), part[:, 1:].reshape(-1), reduction='none')
            losses.append(ce.view(len(part), -1, 32).mean(1))
    values = torch.cat(losses).double()
    return values.mean(dim=1).cpu().tolist() if windows else values.mean().item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--books', type=Path, default=Path(os.getenv('PCAR_INPUTS', HERE.parent / 'inputs'))
    )
    p.add_argument('--suite', choices=EVIDENCE['suites'], default='short')
    p.add_argument('--seed', type=int)
    p.add_argument('--steps', type=int)
    p.add_argument(
        '--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu'
    )
    p.add_argument('--out', type=Path)
    p.add_argument('--skip-eval', action='store_true')
    a = p.parse_args()
    suite = EVIDENCE['suites'][a.suite]
    cfg = suite['config']
    steps = max(cfg['record']) if a.steps is None else a.steps
    seed = cfg['seeds'][0] if a.seed is None else a.seed
    if seed not in cfg['seeds'] or not 1 <= steps <= cfg['steps']:
        p.error(f"Choose a recorded seed {cfg['seeds']} and 1 to {cfg['steps']} steps")
    trial = next(x for x in suite['trials'] if x['seed'] == seed)
    torch.set_num_threads(1)
    train = torch.cat([book(a.books, i, a.device) for i in EVIDENCE['training']])
    tests = {} if a.skip_eval else {i: book(a.books, i, a.device) for i in cfg['books']}
    torch.manual_seed(seed)
    with torch.device(a.device):
        net = LM(cfg['d'], cfg['depth'])
    result = dict(
        suite=a.suite, seed=seed, steps=steps, final_batch_nll=fit(net, train, cfg, trial, steps)
    )
    if tests:
        result['eval'] = {i: evaluate(net, x, cfg) for i, x in tests.items()}
        result['avg_nll'] = float(np.mean(list(result['eval'].values())))
    if a.out:
        with a.out.open('xb') as out:
            torch.save(net.state_dict(), out)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
