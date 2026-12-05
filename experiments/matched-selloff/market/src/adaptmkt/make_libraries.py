"""Generate the two mild price-only training libraries ONCE (non-overwriting).

Usage: python -I make_libraries.py <run_dir> --confirm-lock <parent_lock_token> --archival-official-rerun
Writes libraries/fit_library.npz and libraries/actor_library.npz with keys ONLY open, close
(float64 [E,72,5]) and receipts/libraries_receipt.json. Hidden labels/tau/A are never
written; only a SHA-256 commitment of their bytes is recorded (regenerable from source+seed).
Refuses if any output already exists.

Release note: this entry point regenerates or consumes the completed study's official synthetic
artifacts. It refuses to run unless `--archival-official-rerun` is passed explicitly; such a rerun is a
reproduction, not new evidence, and is NOT authorized by the release. Portable checks use the tests.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adaptmkt import generator as g  # noqa: E402


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path: str) -> str:
    with open(path, "rb") as fh:
        return sha_bytes(fh.read())


def array_sha(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main(argv):
    if "--archival-official-rerun" not in argv:
        raise SystemExit("REFUSED: official training libraries need --archival-official-rerun (not authorized by the release)")
    argv = [a for a in argv if a != "--archival-official-rerun"]
    if len(argv) < 3 or argv[1] != "--confirm-lock":
        raise SystemExit("usage: make_libraries.py <adapt_market_dir> --confirm-lock <token>")
    root, token = argv[0], argv[2]
    libdir = os.path.join(root, "libraries")
    rec_path = os.path.join(root, "receipts", "libraries_receipt.json")
    specs = [("fit_library.npz", g.SEED_FIT, g.E_FIT), ("actor_library.npz", g.SEED_ACTOR, g.E_ACTOR)]
    outs = [os.path.join(libdir, n) for n, _, _ in specs] + [rec_path]
    for p in outs:
        if os.path.exists(p):
            raise SystemExit(f"refusing to overwrite {p}")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generator.py")
    lo, hi = g.mild_return_bounds()
    receipt = {
        "protocol_sha256": "c187009e5b88c77d3b8011c6841da08546d99a2b26b8fea978e3cb7a78c50be6",
        "generator_source_sha256": sha_file(src),
        "make_libraries_source_sha256": sha_file(os.path.abspath(__file__)),
        "parent_lock_token": token,
        "numpy_version": np.__version__,
        "mild_return_hard_bounds": [lo, hi],
        "severe_drop_upper_bound": g.severe_drop_upper_bound(),
        "libraries": {},
    }
    for name, seed, E in specs:
        prices, hidden = g.generate_training_library(seed, E, "mild", allow_official=True)
        r = hidden["r"]
        if not (r.min() >= lo - 1e-15 and r.max() <= hi + 1e-15):
            raise SystemExit("generated return outside analytic mild bounds")
        buf = io.BytesIO()
        np.savez(buf, open=prices["open"], close=prices["close"])
        data = buf.getvalue()
        path = os.path.join(libdir, name)
        with open(path, "xb") as fh:
            fh.write(data)
        counts = {k: int((hidden["labels"] == v).sum()) for k, v in (("C", g.C), ("O", g.O), ("P", g.P))}
        receipt["libraries"][name] = {
            "seed": seed, "episodes": E, "shape": list(prices["open"].shape), "keys": ["open", "close"],
            "file_sha256": sha_bytes(data),
            "price_array_sha256": array_sha(prices["open"], prices["close"]),
            "hidden_commitment_sha256": array_sha(hidden["labels"], hidden["tau"], hidden["A"]),
            "label_counts": counts,
            "realized_return_min_max": [float(r.min()), float(r.max())],
        }
    with open(rec_path, "x", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
