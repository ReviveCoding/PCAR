"""Access PCAR v0.1 implementations together without aliasing 'train', 'kernel' or 'pcar'."""
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def study_module(letter, module):
    # Release directory names contain a literal dot. Give each one a private
    # namespace so ordinary relative imports work without changing those names.
    if letter not in ('a', 'b', 'c'):
        raise ValueError('Choose a, b or c')
    name = f'{__name__}.v01{letter}'
    if name not in sys.modules:
        folder = Path(__file__).resolve().parents[1] / f'PCAR_v0.1{letter}'
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(folder)]
        sys.modules.setdefault(name, module_from_spec(spec))
    return import_module(f'{name}.{module}')


def load_version(letter):
    """Return the public pcar module for one of the three studies."""
    return study_module(letter, 'pcar')


def enable_c4_inference(model, enabled=True, *, relations=False):
    """Opt into NVRTC on an eval-mode CUDA byte model, before capturing graphs.

    With relations=True include supported corrections immediately before O.
    Gradients and traces retain the study implementation.
    """
    from .backbone import HybridBlock
    layers = [m for m in model.modules() if isinstance(m, HybridBlock) and hasattr(m, 'filter')]
    if not layers:
        raise ValueError('No C4 layers in model')
    op = None
    if enabled:
        if model.training or any(not m.filter.is_cuda for m in layers):
            raise ValueError('Move the model to CUDA and call eval() first')
        backend = study_module('b', 'gpu.fused15')
        for device in {m.filter.device for m in layers}:
            backend.warmup(device)
        op = backend.mix_inference
    for m in layers:
        m._fused_mix = op
        m._fused_relation = bool(enabled and relations)
    return model


def configure_inference(model, *, compact_tail=False, history_tile=0, pointwise=False):
    """Optional execution settings. No new weights or changes to training."""
    from .backbone import ByteBlock, ByteBackbone
    import torch
    if model.training or type(history_tile) is not int or history_tile < 0:
        raise ValueError('Call eval() and use a nonnegative integer history tile')
    if pointwise and not next(model.parameters()).is_cuda and not torch.backends.mkldnn.is_available():
        raise RuntimeError('Pointwise CPU fusion requires oneDNN')
    for m in model.modules():
        if isinstance(m, ByteBackbone):
            m.compact_tail = compact_tail
        if isinstance(m, ByteBlock):
            m._pointwise = pointwise
            if hasattr(m, 'history_tile'):
                m.history_tile = history_tile
    return model


def bf16_inference_copy(model, device='cuda'):
    """Build a separate frozen byte LM with the BF16 autocast linear weights.
    Prefer a CPU source. Call only inside inference_mode + CUDA BF16 autocast.
    Keep all embeddings, norms, gains and taps in the original precision.
    """
    import copy
    import torch
    from .backbone import ByteBackbone
    if model.training or torch.device(device).type != 'cuda' or not any(
            isinstance(m, ByteBackbone) for m in model.modules()):
        raise ValueError('Expected a PCAR byte model in eval mode and a CUDA destination')
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Use the FP32 model as source')
    # Supply replacement weights during deepcopy to avoid allocating another
    # complete FP32 model on the device. Never share trainable storage.
    linears = {id(p) for m in model.modules() if isinstance(m, torch.nn.Linear)
               for p in m.parameters(recurse=False)}
    memo = {}
    with torch.no_grad():
        for p in model.parameters():
            dtype = torch.bfloat16 if id(p) in linears else p.dtype
            value = p.detach().to(device=device, dtype=dtype, copy=True)
            memo[id(p)] = torch.nn.Parameter(value, requires_grad=False)
        other = copy.deepcopy(model, memo).to(device)
    return other.eval()
