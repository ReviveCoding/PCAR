"""Shared checks for the byte LM and the frozen Qwen studies."""
import base64
import hashlib
import json
from pathlib import Path
import zlib


def require(ok, label):
    if not ok:
        raise ValueError(f'Mismatch or missing data: {label}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(text):
    return zlib.decompress(base64.b64decode(text, validate=True))


def token_rows(path, expected, count=None):
    """Check both the file's own digest and the original study's digest."""
    rows, meta = json.loads(Path(path).read_bytes())
    if count is not None:
        require(len(rows) == count, path)
    require(sha(json.dumps(rows).encode()) == meta['input'] == expected, path)
    return rows


def offsets_digest(offsets):
    # The original runs hashed raw little-endian 64-bit integers in C order.
    data = offsets.astype('<i8', copy=False)
    return sha(data if data.flags.c_contiguous else data.tobytes())
