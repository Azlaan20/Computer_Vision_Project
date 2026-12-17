"""Explicit download only. Verify each artifact before installing."""

import hashlib
from urllib.request import urlopen

from pipeline import ASSETS, CACHE

if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        with urlopen(url, timeout=120) as response:
            data = response.read(100_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(name)
        (CACHE / name).write_bytes(data)
