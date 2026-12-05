"""Source/protocol receipts and one-shot guards.

Release change: no hard-coded protocol or study directory. The protocol file and the run
directory come from `runmode.RunConfig`; package sources are hashed relative to this package.
"""
import glob
import os
import platform
import sys

import numpy as np

from .runmode import OFFICIAL, RunConfig, assert_authorized
from .serde import sha256_file

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # package root (portfolio/)


def source_files() -> list:
    pats = ["src/tb/*.py", "tests/*.py", "SCHEMA.md", "pytest.ini"]
    files = []
    for p in pats:
        files += glob.glob(os.path.join(ROOT, p))
    return sorted(os.path.relpath(f, ROOT).replace("\\", "/") for f in files)


def source_hashes() -> dict:
    return {f: sha256_file(os.path.join(ROOT, f)) for f in source_files()}


def environment() -> dict:
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_only": True}


def verify_protocol(cfg: RunConfig):
    """Hash the explicitly supplied protocol file. Mandatory in archival-official mode."""
    assert_authorized(cfg)
    if not cfg.protocol:
        if cfg.mode == OFFICIAL:
            raise SystemExit("REFUSED: archival-official mode requires --protocol")
        return None
    h = sha256_file(cfg.protocol)
    if cfg.expected_protocol_sha256 and h != cfg.expected_protocol_sha256:
        raise SystemExit(f"PROTOCOL hash mismatch: {h} != expected {cfg.expected_protocol_sha256}")
    return h


def verify_source_against_receipt(receipt: dict, cfg: RunConfig) -> None:
    if receipt.get("run_config") != cfg.describe():
        raise SystemExit("REFUSED: source receipt was written for a different mode/seeds/sizes")
    now = source_hashes()
    if now != receipt["source_sha256"]:
        diff = sorted(set(now.items()) ^ set(receipt["source_sha256"].items()))
        raise SystemExit(f"source changed since freeze: {diff}")
