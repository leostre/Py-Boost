"""Check and consume the same bytes from an independently pinned input."""
from hashlib import sha256
from pathlib import Path


def verified_bytes(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise RuntimeError(f'frozen input changed: {path}')
    return data
