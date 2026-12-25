"""Byte-level C4 models and binary readouts for frozen Qwen."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

import json
from pathlib import Path
import numpy as np
import torch as t
from pcar_common import study_module
from pcar_common.integrity import unpack

root = Path(__file__).resolve().parent
local = study_module('b', 'gpu.select15')
memory = study_module('b', 'gpu.global15')
kernel = study_module('b', 'large.kernel')
op = study_module('b', 'large.relation15')


def tensor(data, dtype='<f4'):
    return t.from_numpy(np.frombuffer(unpack(data), dtype=dtype).copy())


correction = local.correction
history = memory.read


class ByteLM(t.nn.Module):
    """C4 uses fixed windows. The memory variant reads all completed blocks."""

    def __init__(self, width=640, depth=25, mode='c4/pair'):
        super().__init__()
        if mode.startswith('mem/') and depth < 12:
            raise ValueError('History read requires at least 12 layers.')
        if mode not in (
            'short',
            'pair',
            'sham',
            'legacy',
            'c4/pair',
            'c4/none',
            'c4/square',
            'c4/fast',
            'mem/pair',
            'mem/none',
            'mem/square',
            'mem/sharp',
        ):
            raise ValueError(mode)
        self.mode = mode
        self.net = (memory.Memory if mode.startswith('mem/') else local.Model)(
            width, depth
        ).prepare(mode)

    def forward(self, ids, intervention=''):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError('Expected nonempty [B,T]')
        mode = self.mode
        if intervention:
            if mode not in ('c4/pair', 'mem/pair') or intervention not in (
                'none',
                'invert',
                'square',
            ):
                raise ValueError('Select trained pair path first')
            mode = mode.split('/')[0] + '/' + intervention
        return self.net(ids, mode)


class QwenMargin(t.nn.Module):
    """Return the final attention vector and its binary margin correction.

    Supply rotary queries and keys, unreplicated values and the zero-based
    final token index. Pass the vector through the output projection and
    remaining block, then call score with the B minus A logit and correction.
    """

    def __init__(self, mode='v15', trained=True):
        super().__init__()
        if mode not in ('v15', 'energy', 'linear', 'permuted', 'v15ce'):
            raise ValueError(mode)
        self.mode = mode
        freq = json.loads((root / 'large/frequency.json').read_text())
        self.register_buffer(
            'prior', (1.0 - tensor(freq['counts'], '<u2').double() / freq['size']).float()
        )
        self.a = t.nn.Parameter(t.zeros(168))
        self.r = t.nn.Parameter(t.zeros(3584))
        self.s = t.nn.Parameter(0.03 * t.randn(4, 128, 7))
        self.c = t.nn.Parameter(t.tensor(-2.12))
        self.b = t.nn.Parameter(t.tensor(0.0))
        if trained:
            with (root / 'large/trained.jsonl').open() as f:
                z = next(
                    row for row in map(json.loads, f) if 'params' in row and row['mode'] == mode
                )
            assert z['seed'] == 15173 and z['budget'] == 'fixed' and z['steps'] == 78
            with t.no_grad():
                for k, w in self.named_parameters():
                    w.copy_(tensor(z['params'][k]).reshape_as(w))

    def forward(self, q, k, v, ell, ids):
        n, L = ids.shape
        if not (
            32 <= L <= 128
            and q.shape == (n, 28, 128)
            and k.shape == v.shape == (n, 4, L, 128)
            and ell.shape == (n,)
        ):
            raise ValueError(
                'Expected right-padded Qwen inputs with 32 to 128 positions and matching batch dimensions'
            )
        if bool(((ell < 16) | (ell >= L)).any()):
            raise ValueError(
                'Final token index must be at least 16 and below the padded sequence length'
            )
        with t.autocast(q.device.type, enabled=False):
            H, X, D = op.prepare((q, k, v, ell), self.prior[ids], self.s, self.mode)
            y = H.flatten(1) + kernel.gain(X, 0.5 * self.a.tanh())
            return self._readout(y, D, n)

    def _readout(self, y, D, n):
        delta = (D * self.r.tanh()).sum(-1) * (1.0 / 3584**0.5)
        return y.bfloat16(), delta

    def score(self, gap, delta, sign=1):
        if sign not in (-1, 0, 1) or gap.shape != delta.shape:
            raise ValueError('Bad sign or shape')
        return self.c.exp() * gap.float() + self.b + sign * delta.float()


class BoundedQwenMargin(QwenMargin):
    """Secondary CE experiment. The second output is a pair of confidence and shift inputs."""

    def __init__(self, trained=True):
        super().__init__('v15', trained=False)
        self.b.requires_grad_(False)
        if trained:
            with (root / 'large/bound.jsonl').open() as f:
                z = next(
                    row for row in map(json.loads, f) if 'params' in row and row['mode'] == 'v15'
                )
            assert z['seed'] == 15413 and z['steps'] == 78
            with t.no_grad():
                for k, w in self.named_parameters():
                    w.copy_(tensor(z['params'][k]).reshape_as(w))

    def _readout(self, y, D, n):
        u = (D * self.r.tanh()).view(n, -1, 2).sum(1) / (1792**0.5)
        return y.bfloat16(), u

    def score(self, gap, u, sign=1):
        if sign not in (0, 1) or u.shape != (*gap.shape, 2):
            raise ValueError('Expected two correction values per margin and a sign of 0 or 1')
        base = gap.float() * self.c.exp()
        delta = 0.2 * u[..., 0].tanh() + base * (0.5 * u[..., 1].tanh()).expm1()
        return base + sign * delta
