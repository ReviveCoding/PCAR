"""Benchmark byte model inference against another PCAR checkout."""

import argparse
import gc
import importlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from pcar_common import enable_c4_inference
from pcar_common.runtime import wait_for_gpu

ROOT = Path(__file__).resolve().parent


def load(root, letter):
    folder = root / ('PCAR_v0.1' + letter)
    module = 'pcar'
    if letter == 'c':
        folder, module = folder / 'gpu', 'lm16'
    # Each integrated checkout must import its own backbone. Keep the current
    # package registered for opt-in CUDA imports after the comparison loads.
    flat = {
        'pcar',
        'train',
        'books',
        'inputs',
        'lm16',
        'c4',
        'select15',
        'extended',
        'bins14',
        'global15',
        'kernel',
        'relation15',
        'sparse',
        'mixer14',
        'paths',
    }

    def hidden(name):
        return name in flat or (root != ROOT and name.split('.')[0] == 'pcar_common')

    saved = {k: m for k, m in sys.modules.copy().items() if hidden(k)}
    path = sys.path[:]
    for key in saved:
        sys.modules.pop(key)
    sys.path[:0] = [str(folder), str(root)]
    try:
        mod = importlib.import_module(module)
        if (root / 'pcar_common').is_dir():
            common = Path(sys.modules['pcar_common'].__file__).resolve().parent
            if common != root / 'pcar_common':
                raise RuntimeError('Cross-checkout import in benchmark')
    finally:
        sys.path[:] = path
        for key in tuple(sys.modules):
            if hidden(key):
                del sys.modules[key]
        sys.modules.update(saved)
    if Path(mod.__file__).resolve().parent != folder:
        raise RuntimeError(f'Unexpected {module} module')
    return mod


def model(mod, letter, device):
    torch.manual_seed(8843)
    with torch.device(device):
        if letter == 'a':
            return mod.LM().eval()
        if letter == 'b':
            return mod.ByteLM().eval()
        return mod.PCAR(640, 25).setup('0/center').eval()


def storage(state):
    blocks = (x.untyped_storage() for group in state for x in group)
    return sum({x.data_ptr(): x.nbytes() for x in blocks}.values())


def prompt_memory(mod, net, ids):
    retained = []

    def observe(_, args, result):
        cache = args[-1]
        retained.append(storage(getattr(cache, 'state', cache)))

    hooks = [block.register_forward_hook(observe) for block in net.layers]
    try:
        decoder = mod.Decoder(net, ids)
    finally:
        for hook in hooks:
            hook.remove()
    return dict(retained_bytes=max(retained), final_bytes=storage(decoder.state))


def cuda_graph(fn):
    for _ in range(3):
        expected = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    if not torch.equal(expected, result):
        raise ValueError('Graph replay changed output')

    def replay():
        graph.replay()
        return result

    return replay


def timed(f, device, repeats):
    if device == 'cuda':
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            f()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / repeats
    start = time.perf_counter()
    for _ in range(repeats):
        f()
    return 1000 * (time.perf_counter() - start) / repeats


@torch.inference_mode()
def measure(roots, letter, length, args):
    device = args.device
    gpu = device == 'cuda'
    if gpu:
        wait_for_gpu(5100, 84)
        torch.cuda.empty_cache()
    mods = [load(root, letter) for root in roots]
    nets = [model(mod, letter, device) for mod in mods]
    if args.fused and letter != 'a':
        enable_c4_inference(nets[-1])
    ids = torch.randint(256, (1, length), device=device)
    row = dict(
        study=letter,
        tokens=length,
        params=sum(p.numel() for p in nets[0].parameters()),
        fused=args.fused and letter != 'a',
    )
    with torch.autocast(device, dtype=torch.bfloat16, enabled=gpu, cache_enabled=False):
        if letter == 'a':
            row['prompt'] = [prompt_memory(m, n, ids) for m, n in zip(mods, nets)]
        functions = [
            (lambda m=m, n=n: m.Decoder(n, ids).logits if letter == 'a' else n(ids))
            for m, n in zip(mods, nets)
        ]
        outputs = []
        if gpu:
            row['eager_peak_extra_bytes'] = []
        for fn in functions:
            if gpu:
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
            outputs.append(fn())
            if gpu:
                row['eager_peak_extra_bytes'].append(torch.cuda.max_memory_allocated() - baseline)
        if not all(torch.isfinite(o).all() and torch.equal(o, outputs[0]) for o in outputs):
            raise ValueError('Output mismatch or non-finite values')
        row['compared'] = len(roots) == 2
        del outputs
        if gpu:
            functions = [cuda_graph(fn) for fn in functions]
        times = [[] for _ in roots]
        for i in range(args.samples + 2):
            order = list(range(len(roots)))
            if i % 2:
                order.reverse()
            for j in order:
                ms = timed(functions[j], device, 4 if gpu else 1)
                if i >= 2:
                    times[j].append(ms)
        row['median_ms'] = [statistics.median(x) for x in times]
        row['samples_ms'] = times
        return row


def paired_paths(name, functions, samples, device, *, graph=True, repeats=2):
    """Eager memory, then paired timing. Report drift even for rejected candidates."""
    gpu = device == 'cuda'
    if gpu:
        wait_for_gpu(7400, 81)

    def packed(fn):
        y = fn()
        return (y,) if torch.is_tensor(y) else tuple(y)

    a, b = map(packed, functions)
    if not all(z.isfinite().all() for z in a + b):
        raise ValueError('Nonfinite output')
    row = dict(
        tag=name,
        graph=graph and gpu,
        err=[float((x.float() - y.float()).abs().max()) for x, y in zip(a, b)],
        flips=int((a[0].argmax(-1) != b[0].argmax(-1)).sum()),
    )
    del a, b
    peak, ms = [[], []], [[], []]
    if gpu:
        for i in range(4):
            for j in (i % 2, 1 - i % 2):
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                functions[j]()
                torch.cuda.synchronize()
                peak[j].append(torch.cuda.max_memory_allocated() - base)
        row['extra_bytes'] = peak
        if graph:
            functions = [cuda_graph(fn) for fn in functions]
    for i in range(samples + 2):
        for j in (i % 2, 1 - i % 2):
            v = timed(functions[j], device, repeats if gpu else 1)
            if i >= 2:
                ms[j].append(v)
        if gpu and i % 3 == 2:
            time.sleep(0.025)
    row.update(ms=ms, median_ms=[statistics.median(v) for v in ms])
    print(json.dumps(row, allow_nan=False), flush=True)


@torch.inference_mode()
def path_suite(letter, args):
    from pcar_common import configure_inference, bf16_inference_copy
    from pcar_common.stream import attention

    dev = args.device
    gpu = dev == 'cuda'
    mod = load(ROOT, letter)
    net = model(mod, letter, dev)
    if gpu and letter != 'a':
        enable_c4_inference(net)

    def test(tag, left, right, **opts):
        paired_paths(letter + '_' + tag, [left, right], args.samples, dev, **opts)

    with torch.autocast(dev, dtype=torch.bfloat16, cache_enabled=False, enabled=gpu):
        if letter == 'a':
            tok = torch.randint(256, (32, 1, 1), device=dev)
            ids = torch.randint(256, (1, 129), device=dev)

            def decode(fast):
                dc = mod.Decoder(net, ids, buffered=fast)
                return torch.cat([dc.step(k) for k in tok], 1)

            test('buffer_32', lambda: decode(False), lambda: decode(True), graph=False, repeats=1)
        if gpu and letter == 'a':
            for n in (8192, 32768):
                ids = torch.randint(256, (1, n), device=dev)
                for tile in [2048, 4096] if n == 8192 else [4096, 8192]:
                    test(
                        f'lm_{n}_tile_{tile}',
                        lambda: configure_inference(net)(ids),
                        lambda: configure_inference(net, history_tile=tile)(ids),
                    )
            configure_inference(net)
        if gpu and letter == 'c':
            q, k, v = [
                torch.randn(20, h, 128, 128, device=dev, dtype=torch.bfloat16) for h in [28, 4, 4]
            ]
            test('gqa', lambda: attention(q, k, v), lambda: attention(q, k, v, True), repeats=10)
            del q, k, v
        for mode, seq in [
            ('tile', [8192] if letter == 'a' else []),
            ('tail', [32, 129, 257, 513] if letter == 'b' else []),
            ('fusion', [128, 512, 2048] if gpu and letter != 'a' else []),
            ('ff', [512]),
        ]:
            for n in seq:
                ids = torch.randint(256, (1, n), device=dev)

                def run(flag):
                    if mode == 'fusion':
                        enable_c4_inference(net, relations=flag)
                    else:
                        configure_inference(
                            net,
                            compact_tail=mode == 'tail' and flag,
                            history_tile=512 if mode == 'tile' and flag else 0,
                            pointwise=mode == 'ff' and flag,
                        )
                    return net(ids)

                test(mode + '_' + str(n), lambda: run(False), lambda: run(True))
                configure_inference(net)
                if mode == 'fusion':
                    enable_c4_inference(net)
        if gpu:
            replica = bf16_inference_copy(net)
            if letter != 'a':
                enable_c4_inference(replica, relations=True)
            for n in (128, 512, 2048):
                ids = torch.randint(256, (1, n), device=dev)
                test('frozen_' + str(n), lambda: net(ids), lambda: replica(ids))


def backward_suite(samples):
    from pcar_common import study_module

    op = study_module('b', 'gpu.fused15')
    x = torch.randn(4, 1024, 1920, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 10, 1, 64, device='cuda', requires_grad=True)
    g = torch.randn(10, 1, 64, device='cuda', requires_grad=True)
    grad = torch.randn(4, 1024, 640, dtype=x.dtype, device='cuda')

    def run(mode):
        return torch.autograd.grad(op.Op.apply(x, w, g, mode), (x, w, g), grad)

    paired_paths(
        'backward', [lambda: run(4), lambda: run(12)], samples, 'cuda', graph=False, repeats=4
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        '--reference', type=Path, help='Trusted prior release root (with or without pcar_common)'
    )
    cli.add_argument(
        '--paths',
        action='store_true',
        help='Compare internal execution options with the reference path',
    )
    cli.add_argument(
        '--fused', action='store_true', help='Use the shared BF16 CUDA mixer for b/c inference'
    )
    cli.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    cli.add_argument('--samples', type=int, default=12)
    cli.add_argument('--lengths', type=int, nargs='+', default=[512, 2048])
    cli.add_argument('--studies', choices=list('abc'), nargs='+', default=list('abc'))
    args = cli.parse_args()
    if args.paths and (args.reference or args.fused):
        cli.error('--paths compares internal options, omit --reference and --fused')
    if min(args.lengths) < 1 or args.samples < 1:
        cli.error('Positive lengths and sample count required')
    if args.fused and args.device != 'cuda':
        cli.error('--fused requires --device cuda')
    if 'c' in args.studies and any(n % 128 for n in args.lengths):
        cli.error('The c study needs lengths divisible by 128')
    torch.set_num_threads(1)
    roots = [ROOT]
    if args.reference:
        path = args.reference.resolve()
        if path == ROOT or not all((path / ('PCAR_v0.1' + k)).is_dir() for k in args.studies):
            cli.error('Supply a separate checkout containing the requested studies')
        roots.insert(0, path)
    gpu = args.device == 'cuda'
    if gpu:
        wait_for_gpu(5800, 84)
        torch.cuda.set_per_process_memory_fraction(0.30)
        torch.cuda.set_stream(torch.cuda.Stream())
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                device=torch.cuda.get_device_name() if gpu else 'cpu',
                timing='BF16 CUDA Graph' if gpu else 'FP32 eager',
                order=['reference', 'current'] if args.reference else ['current'],
            )
        ),
        flush=True,
    )
    if args.paths:
        if gpu and 'b' in args.studies:
            backward_suite(args.samples)
        for letter in args.studies:
            path_suite(letter, args)
            gc.collect()
        return
    for letter in args.studies:
        for length in args.lengths:
            print(json.dumps(measure(roots, letter, length, args), allow_nan=False), flush=True)
            gc.collect()


if __name__ == '__main__':
    main()
