"""Download the 3,000 photos of the evaluation, about 80 MB: python evaluation/get_photos.py --data DIR

HaGRID sample by C. Mills, CC BY-SA 4.0. Every photo is compared with the SHA-256 in evaluation/photos_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip"
SIZE = 1009688861
MANIFEST = Path(__file__).resolve().parent / "photos_manifest.json"


class Remote(io.RawIOBase):
    """Reads parts of the archive, so that the rest is not downloaded."""

    def __init__(self) -> None:
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = {0: offset, 1: self.position + offset, 2: SIZE + offset}[whence]
        return self.position

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        n = min(len(buffer), SIZE - self.position)
        if n <= 0:
            return 0
        part = Request(URL, headers={"Range": f"bytes={self.position}-{self.position + n - 1}"})
        with urlopen(part, timeout=60) as r:  # noqa: S310 - the fixed https address above
            data = r.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    folder = ap.parse_args().data
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 16)) as archive:
        names = {Path(n).stem: n for n in archive.namelist() if n.endswith((".jpg", ".jpeg"))}
        for k, name in enumerate(sorted(rows), 1):
            path = folder / "images" / f"{name}.jpg"
            if not path.is_file():
                data = archive.read(names[name])
                if hashlib.sha256(data).hexdigest() != rows[name]["sha256"]:
                    raise SystemExit(f"{name} differs from the manifest")
                path.write_bytes(data)
            if k % 100 == 0:
                print(f"{k} of {len(rows)}", flush=True)
    (folder / "annotations.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
