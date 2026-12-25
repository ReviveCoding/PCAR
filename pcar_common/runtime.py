"""Shared CUDA controls. The caller supplies the original per-study limits."""
import subprocess
import time

import torch


def wait_for_gpu(min_free_mb, max_temp, attempts=180, delay=2):
    for _ in range(attempts):
        row = subprocess.check_output([
            'nvidia-smi', '--query-gpu=temperature.gpu,memory.free,utilization.gpu,power.draw',
            '--format=csv,noheader,nounits'], text=True).splitlines()[0]
        temp, free, busy, watts = map(float, row.split(','))
        if temp < max_temp and free > min_free_mb:
            return [temp, free, busy, watts]
        time.sleep(delay)
    raise RuntimeError('Insufficient GPU headroom')


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def capture_backward(backward, tolerance=.01):
    """Warm up three times, capture on the caller's stream, test one replay."""
    for _ in range(3):
        baseline = backward()
    sync()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = backward()
    graph.replay()
    if not abs(loss.item() - baseline.item()) < tolerance:
        raise RuntimeError('CUDA graph warmup mismatch')
    return graph, loss


class ReplayWindows:
    """A strided corpus view and one start per window, never a dense index grid.

    Reading a batch still runs inside the original timed update, preserving
    accounting for data gathering. Index tensors stay on the corpus device.
    """
    def __init__(self, data, offsets, width=513):
        self.view = data.unfold(0, width, 1)
        self.starts = torch.as_tensor(offsets, device=data.device)

    def __getitem__(self, index):
        return self.view[self.starts[index]]


@torch.no_grad()
def snapshot(tensors, previous=None):
    """Refresh an independent timing checkpoint, never alias the fixed checkpoint."""
    if previous is None:
        return [value.detach().clone() for value in tensors]
    if len(previous) != len(tensors):
        raise ValueError('A checkpoint cannot change parameter count')
    bulk_copy = getattr(torch, '_foreach_copy_', None)
    if bulk_copy is not None and len(previous) > 1:
        bulk_copy(previous, list(tensors))
    else:
        for saved, current in zip(previous, tensors):
            saved.copy_(current)
    return previous
