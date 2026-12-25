"""Gutenberg raw-byte operations. Edition selection belongs to the calling study."""
from pathlib import Path
import time
import urllib.request

from .integrity import require, sha


def bounds(raw):
    """Exclude the marker lines without normalizing CRLF or decoding text."""
    start = raw.index(b'\n', raw.index(b'*** START OF')) + 1
    return start, raw.index(b'*** END OF', start)


def sections(raw):
    lo, hi = bounds(raw)
    return raw[:lo], raw[lo:hi], raw[hi:]


def body(raw):
    lo, hi = bounds(raw)
    return raw[lo:hi]


def body_tensor(raw, device='cuda'):
    """Create unpadded byte tokens with one writable host copy."""
    import torch
    lo, hi = bounds(raw)
    buf = bytearray(memoryview(raw)[lo:hi])
    return torch.frombuffer(buf, dtype=torch.uint8).to(device=device, dtype=torch.long)


def verified_lengths(folder, digests):
    lengths = {}
    for key, digest in digests.items():
        path = Path(folder) / f'book{key}.bin'
        raw = path.read_bytes()
        require(sha(raw) == digest, path)
        lo, hi = bounds(raw)
        require(hi - lo > 513, path)
        lengths[int(key)] = hi - lo
    return lengths


def data(i, cache):
    """Prefer shared input, then the working copy. Never overwrite either file."""
    filename = Path(f'book{i}.bin')
    source = Path(cache) / filename
    if not source.exists():
        source = filename
    if source.exists():
        raw = source.read_bytes()
        require(len(raw) > 5000, source)
        bounds(raw)
        return raw

    url = f'https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt'
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=35) as response:
                raw = response.read()
            require(len(raw) > 5000, url)
            bounds(raw)
            break
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)
    with filename.open('xb') as writer:
        writer.write(raw)
    return raw
