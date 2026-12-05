"""Write the prefit lock (refuses overwrite). Reads only the two training-library files' BYTES for sha256.

Release changes: no hard-coded repository or plan path (`--plan` and `--repo` are explicit; the repo
defaults to the checkout containing this file), the lock is written to `--out-dir`, and the script
refuses to run without `--archival-official-rerun`. The plan must hash to the frozen PLAN_SHA256, so the
sanitized ../../PROTOCOL.md shipped in the release is refused.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from adaptsel.actor_torch import TorchActor, params_hash  # noqa: E402
from adaptsel.branches import make_draws  # noqa: E402
from adaptsel.config import CONFIG, PLAN_SHA256  # noqa: E402
from adaptsel.hashing import AUDITED_SOURCES, ROOT, sha256_file, source_hashes  # noqa: E402

DEFAULT_REPO = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))  # repository root containing experiments/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--actor", required=True)
    ap.add_argument("--market-receipt", default="")
    ap.add_argument("--tests-log", required=True)
    ap.add_argument("--plan", required=True, help="frozen plan file (must match PLAN_SHA256)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="repository root holding the audited ledger sources")
    ap.add_argument("--out-dir", required=True, help="explicit directory for the lock file")
    ap.add_argument("--archival-official-rerun", action="store_true")
    args = ap.parse_args()
    if not args.archival_official_rerun:
        sys.exit("REFUSED: the prefit lock belongs to the official run; pass --archival-official-rerun (not authorized by the release)")
    PLAN, REPO = args.plan, args.repo
    out = os.path.join(args.out_dir, "prefit_lock_v3.json")
    if os.path.exists(out):
        sys.exit("refusing to overwrite prefit_lock_v3.json")
    if sha256_file(PLAN) != PLAN_SHA256:
        sys.exit("plan sha mismatch")
    audited = {k: sha256_file(os.path.join(REPO, k)) for k in AUDITED_SOURCES}
    if audited != AUDITED_SOURCES:
        sys.exit("audited ledger source changed")
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = CONFIG
    lock = {
        "what": "learner prefit lock v3, matched selloff adaptation pilot v1 (private, synthetic-only); supersedes unused v1 9f517fad and v2 d629c779 (v3 adds shock-tape parity tests + addendum clarifications; model code identical to v2)",
        "superseded_lock_sha256": ["9f517fad00c0ab7455c8f5a353482cf255e7f7c02b3387cee223a3ecd97fc642", "d629c779cae4899d767303b9a3317864cb56ed030d9db58fa75cfc789e20194b"],
        "plan_path": os.path.basename(PLAN), "plan_sha256": PLAN_SHA256,
        "repo_head_reference_only": head,
        "audited_sources_reused_sha256": audited,
        "source_sha256": source_hashes(),
        "addendum_sha256": sha256_file(os.path.join(ROOT, "PREFIT_ADDENDUM.md")),
        "tests_log_sha256": sha256_file(args.tests_log), "tests_log_path": os.path.abspath(args.tests_log),
        "config": json.loads(json.dumps(cfg.to_dict())),
        "data": {"fit_path": os.path.abspath(args.fit), "fit_sha256": sha256_file(args.fit), "fit_episodes": 192,
                 "actor_path": os.path.abspath(args.actor), "actor_sha256": sha256_file(args.actor), "actor_episodes": 240,
                 "market_receipt_path": os.path.abspath(args.market_receipt) if args.market_receipt else "",
                 "market_receipt_sha256": sha256_file(args.market_receipt) if args.market_receipt else ""},
        "draws_sha256": {str(s): make_draws(s, cfg.draw_namespace, 240, cfg.updates, cfg.batch, cfg.first_decision,
                                            cfg.last_decision, cfg.horizon)["sha256"] for s in cfg.seeds},
        "init_param_sha256": {str(s): params_hash(TorchActor(s, cfg.hidden, cfg.head_init_std, cfg.feature_scale).numpy_params())
                              for s in cfg.seeds},
        "env": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "platform": platform.platform()},
        "run_command": "python run_once.py --fit FIT --actor ACTOR --lock LOCK --lock-sha <sha> --clearance <note> --out-dir DIR --archival-official-rerun",
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        json.dump(lock, f, indent=1)
    print(out, sha256_file(out))


if __name__ == "__main__":
    main()
