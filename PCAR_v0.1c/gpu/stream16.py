"""Stream Qwen layers in v0.1c batches and save the final-query features."""

from pathlib import Path
import sys
from inputs import find_input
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


def room(minmb=4800):
    return wait_for_gpu(minmb, 83)


def main():
    extract(
        sys.argv[1],
        sys.argv[2],
        find_input('tasks16.tmp'),
        room,
        batch=20,
        memory_fraction=0.32,
        initial_free=8900,
        output='keys16.safetensors',
        groups='groups16.json',
        sources=['corpus.py', 'stream16.py', 'prompt16.py'],
    )


if __name__ == '__main__':
    main()
