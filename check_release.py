"""Verify file digests, run CPU tests and recompute the archived metrics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
A, B, C = [ROOT / ('PCAR_v0.1' + letter) for letter in 'abc']


def validate_files():
    files = json.loads((ROOT / 'manifest.json').read_bytes())['files']
    for rel, expected in files.items():
        path = ROOT / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Release file changed or missing: {rel}')
    print('Release files matched:', len(files), flush=True)


def validate_measurements():
    import numpy as np
    from statistics import median
    from math import isclose

    data = json.loads((ROOT / 'evidence/measurements.json').read_bytes())
    tests = data['byte_replay']
    a = tests['a']
    suite = json.loads((A / 'evidence.json').read_bytes())['suites'][a['suite']]
    prior = next(row for row in suite['trials'] if row['seed'] == a['seed'])
    for name, saved in prior['stages'].items():
        current = a['results'][name]
        expected = [saved['scores'][str(i)] for i in suite['config']['books']]
        errors = np.abs(np.array(current['scores']) - np.array(expected))
        if current['step'] != saved['step'] or errors.size != 48 or not errors.max() <= 1e-6:
            raise ValueError('A replay mismatch')
    # Seed 15121 has six windows per book in the standalone v0.1b run.
    for key, mean in [('step160', 2.251810525), ('step384', 1.9515633729)]:
        values = np.asarray(tests['b'][key])
        if (
            tests['b']['seed'] != 15121
            or values.shape != (8, 6)
            or abs(values.mean() - mean) > 5e-11
            or not np.isfinite(values).all()
        ):
            raise ValueError('B replay mismatch')
    c = tests['c']
    archive = map(json.loads, (C / 'gpu/lm16.jsonl').read_bytes().splitlines())
    prior = next(r for r in archive if r.get('seed') == c['seed'] and r.get('arm') == c['arm'])
    if (
        c['starts'] != prior['starts']
        or set(c['scores']) != {'y', 'cut', 'short', 'long', 'offset'}
        or any(prior['data']['fixed'][k] != v for k, v in c['scores'].items())
    ):
        raise ValueError('C replay mismatch')
    summary = data['qwen']
    if any(
        summary[k]['exact'] != n or summary[k]['n'] != n
        for k, n in [('prior', 128), ('fresh', 104)]
    ):
        raise ValueError('Qwen margin mismatch')
    runs = data['gpu'][1:]
    if len(runs) != 6 or {(r['study'], r['tokens']) for r in runs} != {
        (v, t) for v in 'abc' for t in (512, 2048)
    }:
        raise ValueError('Missing benchmark configuration')
    for row in runs:
        if (
            not row['compared']
            or len(row['samples_ms']) != 2
            or any(
                len(x) != 12 or not isclose(median(x), m)
                for x, m in zip(row['samples_ms'], row['median_ms'])
            )
        ):
            raise ValueError('Benchmark summary mismatch')
    update = data['efficiency']
    for name, rounds, studies, samples in [('fused', 3, 'abc', 16), ('standard', 1, 'bc', 12)]:
        trials = update[name]
        if len(trials) != rounds:
            raise ValueError('Unexpected timing round count')
        for trial in trials:
            rows = trial[1:]
            expected = {(letter, n) for letter in studies for n in (512, 2048)}
            if (
                len(rows) != len(expected)
                or {(row['study'], row['tokens']) for row in rows} != expected
            ):
                raise ValueError('Unexpected timing matrix')
            for row in rows:
                pair = row['samples_ms']
                if (
                    not row['compared']
                    or row['fused'] != (name == 'fused' and row['study'] != 'a')
                    or len(pair) != 2
                    or len(row['median_ms']) != 2
                    or any(
                        len(x) != samples or not all(0 < v < np.inf for v in x) or median(x) != m
                        for x, m in zip(pair, row['median_ms'])
                    )
                ):
                    raise ValueError('Unpaired or invalid update measurement')
    qwen = update['qwen']
    if (
        qwen['layers'] != 28
        or qwen['rows'] != 312
        or qwen['finite_b_readouts'] != 6
        or any(
            qwen[k]['exact'] != n or qwen[k]['max_abs'] != 0
            for k, n in [('prior', 128), ('fresh', 104)]
        )
        or len(qwen['feature_error']) != 6
        or any(qwen['feature_error'].values())
    ):
        raise ValueError('Qwen regression in efficiency run')
    options = data['execution_options']

    def require(condition, text):
        if not condition:
            raise ValueError(text)

    for group in ('cpu', 'cpu_attention'):
        for row in options[group]:
            for key, n in [('wall', 6), ('cpu', 6), ('rss_kib', 3)]:
                pair = row[key]
                require(
                    len(pair) == 2
                    and all(len(x) == n for x in pair)
                    and np.isfinite(pair).all()
                    and np.min(pair) > 0,
                    'Incomplete host comparison',
                )
    require(len(options['cpu']) == 11 and len(options['cpu_attention']) == 2, 'Missing CPU cases')
    require(
        {(i, k) for i, k, *_ in options['scores']} == {(i, k) for i in range(6) for k in (0, 1)},
        'Missing worker timing pair',
    )
    for key in ('gpu', 'gpu_repeat'):
        for item in options[key]:
            t, m = item['ms'], item['peak']
            require(
                len(t) == len(m) == 2
                and len(t[0]) == len(t[1]) >= 6
                and len(m[0]) == len(m[1]) == 4
                and np.isfinite(t).all()
                and np.min(t) > 0
                and np.min(m) > 0,
                'Missing device measurement',
            )
            if any(k in item['tag'] for k in ('_fusion_', '_frozen_', 'a_lm_', 'a_attention_')):
                require(not any(item['err']) and not item['flips'], 'Precision regression')
    expected = {(letter, seed) for letter in 'abc' for seed in (71, 97, 133)}
    actual = {
        (row['stepcheck'], row['seed'])
        for row in options['training']
        if row['steps'] == 4 and row['diffs'] == [0, 0, 0]
    }
    require(actual == expected, 'Short training regression')
    require(len(options['qwen']) == 5, 'Missing frozen checks')
    for row in options['qwen']:
        require(
            row['layers'] == 28
            and row['rows'] == 312
            and row['finite_b_readouts'] == 6
            and row['prior']['exact'] == 128
            and row['fresh']['exact'] == 104
            and len(row['feature_error']) == 6
            and not any(row['feature_error'].values()),
            'Frozen readout regression',
        )
    print('PASS saved replay results and GPU timing medians', flush=True)


def integration():
    import torch
    from pcar_common import load_version
    from pcar_common.backbone import ByteBlock
    from pcar_common.stream import block, qkv, rotation

    torch.set_num_threads(1)
    torch.manual_seed(8843)
    names = ('pcar', 'train', 'paths', 'kernel', 'inputs', 'relation15')
    before = [sys.modules.get(k) for k in names]
    a, b, c = [load_version(k) for k in 'abc']
    if before != [sys.modules.get(k) for k in names]:
        raise RuntimeError('Imports replaced another module')
    models = [a.LM(64, 5), b.ByteLM(64, 5)]
    if not all(isinstance(x, ByteBlock) for net in (models[0], models[1].net) for x in net.layers):
        raise RuntimeError('Shared block not in use')
    ids = torch.randint(256, (2, 137))
    for net in models:
        y = net(ids)
        if y.shape != (2, 137, 256) or not torch.isfinite(y).all():
            raise RuntimeError('Invalid byte logits')
        y.square().mean().backward()
        if not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
            raise RuntimeError('Invalid gradient')
    q, k, v = torch.randn(3, 2, 1, 35, 64)
    mod = c.C4Residual(1, 64, mode='v15')
    v15_correction = b.correction(k, v, mod.gamma, 'pair', True)
    torch.testing.assert_close(mod(q, k, v), v15_correction, rtol=0, atol=0)
    # Same Qwen GQA ratio as the study, scaled-down input and MLP widths.
    d = 7 * 128

    def rand(*size):
        return 0.04 * torch.randn(size)

    w = {
        'input_layernorm.weight': torch.ones(d),
        'post_attention_layernorm.weight': torch.ones(d),
        'self_attn.o_proj.weight': rand(d, 7 * 128),
        'mlp.gate_proj.weight': rand(128, d),
        'mlp.up_proj.weight': rand(128, d),
        'mlp.down_proj.weight': rand(d, 128),
    }
    for key, n in [('q', 7), ('k', 1), ('v', 1)]:
        w[f'self_attn.{key}_proj.weight'] = rand(n * 128, d)
        w[f'self_attn.{key}_proj.bias'] = rand(n * 128)
    x, rot = rand(2, 35, d), rotation(35, device='cpu')
    a, _ = block(w, x, rot, True)
    b, _ = block(w, x, rot, True, projected=qkv(w, x, rot))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    grouped, _ = block(w, x, rot, True, gqa=True)
    torch.testing.assert_close(a, grouped, rtol=2e-5, atol=3e-6)
    print('PASS shared imports, byte models, relation and projection reuse', flush=True)


def check_fast_paths():
    import numpy as np
    import torch
    from torch.nn import functional as F
    from pcar_common.backbone import c4_mix, local_attention
    from pcar_common.stream import _embed_rows
    from pcar_common.runtime import ReplayWindows, snapshot

    def exact(a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    torch.manual_seed(2951)
    for length in (1, 2, 3, 4, 128, 256):
        packed = torch.randn(2, length, 3, 3, 64, requires_grad=True)
        taps = torch.randn(4, 3, 1, 64, requires_grad=True)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind()

        def compare(a, b, params):
            exact(a, b)
            grad = torch.randn_like(a)
            for u, w in zip(
                torch.autograd.grad(a, params, grad, retain_graph=True),
                torch.autograd.grad(b, params, grad, retain_graph=True),
            ):
                exact(u, w)

        padded = F.pad(k * v, (0, 0, 3, 0))
        reference = q * sum(padded[:, :, 3 - j : 3 - j + length] * taps[j] for j in range(4))
        compare(c4_mix(q, k, v, taps), reference, (packed, taps))
        with torch.no_grad():
            exact(c4_mix(q, k, v, taps), reference)
        if length >= 128:
            blocks = [p.reshape(-1, 1, 64, 64) for p in (q, k, v)]
            expected = F.scaled_dot_product_attention(*blocks, is_causal=True).view_as(q)
            compare(local_attention(q, k, v, 64), expected, (packed,))

    # The combined batch fits a block, but neither document does.
    try:
        local_attention(q[:, :, :32], k[:, :, :32], v[:, :, :32], 64)
    except ValueError:
        pass
    else:
        raise AssertionError('Attention crossed a document or head boundary')

    table = torch.randn(31, 16, dtype=torch.bfloat16)
    ids = np.array([[30, 3, 3, 0], [9, 30, 0, 3]], dtype=np.int64)
    exact(_embed_rows(table, ids, 'cpu'), table[torch.from_numpy(ids)])
    stream = torch.arange(543)
    samples = ReplayWindows(stream, ids)
    exact(samples[:], stream[torch.from_numpy(ids)[:, :, None] + torch.arange(513)])
    live = [torch.randn(3, 5), torch.randn(7)]
    fixed, timed = snapshot(live), snapshot(live)
    for value in live:
        value.zero_()
    saved = snapshot(live, timed)
    for a, b, c in zip(fixed, timed, saved):
        assert a.any() and b is c and not b.any()
    print(
        'PASS independent attention and C4 gradients, indexed embeddings, windows and snapshots',
        flush=True,
    )


def check_execution_options():
    import torch
    from pcar_common import load_version, configure_inference
    from pcar_common.backbone import partial_attention
    from torch.nn import functional as F

    torch.manual_seed(61571)
    a, b = load_version('a'), load_version('b')
    ids = torch.randint(256, (2, 273))
    net = a.LM(128, 3, B=8).eval()
    with torch.inference_mode():
        for n in (1, 7, 8, 9, 16, 57):
            ref, fast = a.Decoder(net, ids[:, :n]), a.Decoder(net, ids[:, :n], buffered=True)
            for idx in range(n, n + 40):
                token = ids[:, idx : idx + 1]
                torch.testing.assert_close(fast.step(token), ref.step(token), rtol=0, atol=0)
        ref = net(ids)
        for tile in (1, 17, 64, 512):
            configure_inference(net, history_tile=tile)
            torch.testing.assert_close(net(ids), ref, atol=3e-6, rtol=2e-5)
        variant = ids.clone()
        variant[:, 132:] ^= 13
        torch.testing.assert_close(net(variant)[:, :132], net(ids)[:, :132], rtol=0, atol=0)
        for n in (1, 7, 8, 65, 127, 128, 129, 255, 257):
            q, k, v = torch.randn(3, 2, 3, n, 64)
            expected = torch.cat(
                [
                    F.scaled_dot_product_attention(*tensors, is_causal=True)
                    for tensors in zip(*(u.split(128, dim=2) for u in (q, k, v)))
                ],
                2,
            )
            torch.testing.assert_close(partial_attention(q, k, v, 128), expected)
        for mode in ('c4/pair', 'c4/square', 'c4/none', 'c4/fast', 'mem/pair'):
            m = b.ByteLM(128, 12 if mode.startswith('mem') else 4, mode).eval()
            for n in (1, 32, 33, 125, 128, 129, 257):
                expected = configure_inference(m)(ids[:, :n])
                y = configure_inference(m, compact_tail=True)(ids[:, :n])
                torch.testing.assert_close(y, expected, atol=3e-6, rtol=2e-5)
    # Inference options leave gradients and checkpoint keys unchanged.
    for m in (net, b.ByteLM(64, 4).eval()):
        params = list(m.parameters())
        names = tuple(m.state_dict())

        def backward():
            out = m(ids[:, :137])
            return torch.autograd.grad(out.square().mean(), params, allow_unused=True)

        configure_inference(m)
        left = backward()
        configure_inference(
            m, compact_tail=True, history_tile=25, pointwise=torch.backends.mkldnn.is_available()
        )
        right = backward()
        assert names == tuple(m.state_dict())
        for x, y in zip(left, right):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    print(
        'PASS buffered decoding, tiled causal history, ragged tails and reference gradients',
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--inputs', type=Path, help='Check local raw inputs and all archived sampling records'
    )
    p.add_argument('--model', type=Path, help='Also check Qwen metadata and weight shard headers')
    p.add_argument('--recency', action='store_true', help='Repeat the 60 CPU recency training runs')
    args = p.parse_args()
    if not __debug__:
        p.error('The archived checks require Python assertions')
    if args.model and not args.inputs:
        p.error('--model requires --inputs')
    validate_files()
    validate_measurements()
    integration()
    check_fast_paths()
    check_execution_options()
    env = dict(
        os.environ,
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        PYTHONIOENCODING='utf-8',
        PYTHONUTF8='1',
    )

    def run(folder, *argv):
        result = subprocess.run(
            [sys.executable, '-B', *argv],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        if result.returncode:
            raise RuntimeError(f'{folder.name}/{argv[0]}\n{result.stdout}\n{result.stderr}')
        print('PASS', folder.name, argv[0], flush=True)

    for folder, script in [(A, 'test.py'), (B, 'test_api.py'), (C, 'test_module.py')]:
        run(folder, script)
    extra = ['--inputs', args.inputs.resolve()] if args.inputs else []
    assets = ['--model', args.model.resolve()] if args.model else []
    run(B, 'verify.py', '--sibling', C, *extra, *assets)
    if args.inputs:
        run(A, 'inputs.py', *extra)
        run(C, 'check_inputs.py', *extra)
    run(C, 'gpu/checks.py')
    run(C, 'gpu/audit16.py')
    with TemporaryDirectory() as output_dir:
        run(C, 'replay.py', 'scores', Path(output_dir) / 'scores')
        if args.recency:
            run(C, 'replay.py', 'recency', Path(output_dir) / 'recency')
    print('CPU checks passed.')


if __name__ == '__main__':
    main()
