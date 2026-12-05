"""Stage 0: run tests, then freeze source/protocol/config hashes BEFORE any study RNG.

Usage (from src/): python -m tb.stage0_receipt --run-dir DIR [--protocol FILE]
Fixture mode by default; official seeds/sizes only with --archival-official-rerun.
"""
import datetime
import os
import subprocess
import sys

from . import config as K
from .receipts import ROOT, environment, source_hashes, verify_protocol
from .runmode import RunConfig, parse_args, sizes
from .serde import write_json


def run(cfg: RunConfig):
    for p in (cfg.source_receipt, cfg.fit_freeze, cfg.eval_started):
        if os.path.exists(p):
            raise SystemExit(f"refusing: {p} already exists")
    proto = verify_protocol(cfg)
    before = source_hashes()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       cwd=ROOT, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("tests failed; no receipt written")
    after = source_hashes()
    if before != after:
        raise SystemExit("source changed during tests")
    os.makedirs(cfg.receipts, exist_ok=True)
    constants = {k: getattr(K, k) for k in dir(K) if k.isupper()}
    receipt = {"stage": "source_protocol_receipt", "protocol_path_sha256": proto,
               "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "official_rng_drawn_before_receipt": False,
               "run_config": cfg.describe(), "run_sizes": sizes(cfg),
               "source_sha256": after, "config": constants, "environment": environment(),
               "pytest_returncode": r.returncode, "pytest_summary": tail}
    h = write_json(cfg.source_receipt, receipt, exclusive=True)
    print("source receipt", cfg.source_receipt, h, tail)


def main(argv=None):
    run(parse_args(argv, prog="tb.stage0_receipt"))


if __name__ == "__main__":
    main()
