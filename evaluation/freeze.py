"""Fingerprint of everything that decides a held-out result: code, settings, protocol, data and locked packages.

python evaluation/freeze.py --write     before the held-out run
python evaluation/freeze.py             afterwards: fails if one of the files is no longer the same
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "configs" / "freeze_videos.json"
FILES = (
    "docs/PROTOCOL_VIDEOS.md",
    "configs/default.json",
    "configs/version_2.json",
    "evaluation/requirements-evaluated.txt",  # requirements-lock.txt of the held-out run; the current one may be newer
    "evaluation/videos.json",
    "evaluation/videos.py",
    "evaluation/evaluate_videos.py",
    "perception/**/*.py",
)


# The release number was raised after the run. It is the only accepted difference.
RELEASE = (b'__version__ = "2.1.0"', b'__version__ = "1.1.0"')


def fingerprint() -> dict[str, str]:
    paths = sorted({p for pattern in FILES for p in ROOT.glob(pattern)})
    # line endings are normalised, so a Windows checkout gives the same values
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n").replace(*RELEASE)
        ).hexdigest()
        for p in paths
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    now = fingerprint()
    if ap.parse_args().write:
        TARGET.write_text(json.dumps(now, indent=1) + "\n", newline="\n")
        return 0
    old = json.loads(TARGET.read_text())
    changed = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
    print("\n".join(f"changed since the freeze: {k}" for k in changed) or f"{len(old)} files as frozen")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
