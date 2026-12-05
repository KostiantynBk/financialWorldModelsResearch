from __future__ import annotations

import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
AUDITED_SOURCES = {
    "experiments/learned-allocation/src/learned_allocation/ledger.py":
        "01f5fb489ec188e057d01561a8837a0945d2ff72f8928fd4b34f9037e3cb07b8",
    "experiments/learned-allocation/src/learned_allocation/simplex.py":
        "e82fcb8c1a3168b055304c3b01d107c355adbc7e08a478730b8db717cfe07da6",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_hashes() -> dict:
    out = {}
    for base in ("src", "tests"):
        d = os.path.join(ROOT, base)
        for dirpath, dirnames, files in os.walk(d):
            dirnames[:] = sorted(x for x in dirnames if x != "__pycache__")
            for fn in sorted(files):
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    out[os.path.relpath(p, ROOT).replace(os.sep, "/")] = sha256_file(p)
    return out
