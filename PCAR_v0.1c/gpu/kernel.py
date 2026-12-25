"""One final-query conditional pair per head. Input projections inherited from Qwen."""
from pcar_common.qwen import base, fixed, fixed_paths, gain, gather, std, zscore


def gather_pos(v, loc):
    return gather(v, loc)


def make(x, omega, steer, mode):
    if mode not in ('ha', 'v'):
        raise ValueError(mode)
    return fixed_paths(x, mode)
