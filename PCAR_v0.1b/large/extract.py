"""Stream Qwen layers in v0.1b batches and save the final-query features."""

from pathlib import Path as _Path
import sys as _sys

_project_root = _Path(__file__).resolve().parent.parent.parent
if (_project_root / 'pcar_common').is_dir() and str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))

from pathlib import Path
import sys
from pcar_common.integrity import sha
from pcar_common.runtime import sync, wait_for_gpu
from pcar_common.stream import (
    Reader,
    block,
    encode,
    extract,
    finish,
    head,
    norm,
    qkv,
    rope,
    rotation,
    scores,
)


def room(minmb=3400):
    return wait_for_gpu(minmb, 85)


def main():
    pairs = Path('pairs15.tmp').is_file()
    extract(
        sys.argv[1],
        sys.argv[2],
        'pairs15.tmp' if pairs else 'tokens12.tmp',
        room,
        batch=32,
        memory_fraction=0.47,
        initial_free=10100,
        output='features12.safetensors',
        groups='groups12.json',
        sources=['corpus.py', 'extract.py'] + (['paired15.py'] if pairs else []),
    )


if __name__ == '__main__':
    main()
