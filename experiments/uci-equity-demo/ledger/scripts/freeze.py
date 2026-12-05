"""Freeze source + tests: run the fabricated test suite, then hash every .py file.

  python -I scripts/freeze.py --receipt FREEZE_RECEIPT.json [--note TEXT]

Refuses to overwrite an existing receipt and refuses to write one if tests fail.
run_demo.py --freeze RECEIPT re-hashes the same files and aborts on any mismatch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_DIRS = ("src", "scripts", "tests")  # must match run_demo.FROZEN_DIRS


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): sha256(p)
            for d in FROZEN_DIRS for p in sorted((ROOT / d).rglob("*.py"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", required=True, type=Path)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.receipt.exists():
        raise SystemExit(f"{a.receipt} exists; refusing to overwrite a freeze receipt")
    before = source_hashes()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(ROOT / "tests")], cwd=ROOT, capture_output=True, text=True)
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if proc.returncode != 0:
        print(proc.stdout[-4000:], proc.stderr[-2000:])
        raise SystemExit(f"tests failed ({tail}); not freezing")
    after = source_hashes()
    if before != after:
        raise SystemExit("sources changed while tests ran; not freezing")
    import numpy
    receipt = dict(
        frozen_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        note=a.note, pytest_summary=tail, python=platform.python_version(),
        numpy=numpy.__version__, source_sha256=after,
    )
    a.receipt.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"frozen {len(after)} files; {tail}; receipt sha256 {sha256(a.receipt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
