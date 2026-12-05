"""Protocol / receipt verification shared by the stage scripts."""
import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np

from .config import PACKAGE_ROOT
from .receipts import read_json, sha256_file, tree_hashes
from .runtime import OFFICIAL, RunConfig, assert_authorized

SOURCE_SUBDIRS = ("src", "tests")
DOC_FILES = ("SCHEMA.md",)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def env_info() -> dict:
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()}


def verify_protocol(cfg: RunConfig) -> dict:
    assert_authorized(cfg)
    if cfg.protocol is None:
        if cfg.mode == OFFICIAL:
            raise SystemExit("REFUSED: archival-official mode requires --protocol")
        return {"protocol_sha256": None, "protocol_check": "fixture mode: no protocol file supplied"}
    got = sha256_file(cfg.protocol)
    exp = cfg.expected_protocol_sha256
    if exp is not None and got != exp:
        raise SystemExit(f"PROTOCOL HASH MISMATCH {got} != expected {exp}")
    out = {"protocol_sha256": got, "expected_protocol_sha256": exp}
    if cfg.protocol_lock is not None:
        lock = read_json(cfg.protocol_lock)
        if lock.get("protocol_sha256") != got:
            raise SystemExit("protocol lock does not match protocol hash")
        out["protocol_lock_sha256"] = sha256_file(cfg.protocol_lock)
    return out


def current_source_hashes() -> dict:
    h = tree_hashes(PACKAGE_ROOT, SOURCE_SUBDIRS)
    for d in DOC_FILES:
        h[d] = sha256_file(PACKAGE_ROOT / d)
    return h


def verify_prefit(cfg: RunConfig):
    path = cfg.receipt_dir / "prefit_receipt.json"
    rec = read_json(path)
    if rec.get("run_config") != cfg.describe():
        raise SystemExit("REFUSED: prefit receipt was written for a different mode/seeds/sizes")
    cur = current_source_hashes()
    if cur != rec["source_hashes"]:
        diff = sorted(set(cur.items()) ^ set(rec["source_hashes"].items()))
        raise SystemExit(f"SOURCE CHANGED SINCE PREFIT RECEIPT: {diff}")
    if not rec.get("pytest_passed"):
        raise SystemExit("prefit receipt says tests did not pass")
    return rec, sha256_file(path)


def verify_file_hashes(root, mapping: dict) -> None:
    for rel, h in mapping.items():
        got = sha256_file(root / rel)
        if got != h:
            raise SystemExit(f"HASH MISMATCH {rel}: {got} != {h}")


def verify_fit(cfg: RunConfig):
    path = cfg.fit_dir / "fit_receipt.json"
    rec = read_json(path)
    verify_file_hashes(cfg.run_dir, rec["artifact_hashes"])
    return rec, sha256_file(path)


def verify_sealed(cfg: RunConfig):
    path = cfg.eval_dir / "sealed_estimates_receipt.json"
    rec = read_json(path)
    verify_file_hashes(cfg.run_dir, rec["artifact_hashes"])
    return rec, sha256_file(path)


def save_npz_exclusive(path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        np.savez(f, **arrays)


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True)
