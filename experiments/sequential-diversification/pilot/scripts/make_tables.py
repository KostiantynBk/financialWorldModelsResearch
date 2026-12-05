"""Build complete greedy decision tables from frozen capsules only (no law access)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policies import load_policy, POLICY_TYPES, content_digest  # noqa: E402
from src.tables import build_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "tables"
    if out.exists() and any(out.iterdir()):
        sys.exit("tables/ already populated: refusing to overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for cap in sorted((root / "capsules").iterdir()):
        cfg = json.loads((cap / "config.json").read_text())
        if cfg["type"] not in POLICY_TYPES:
            continue
        t0 = time.perf_counter()
        pol = load_policy(cap)
        tab = build_table(pol.choose_batch, cfg["magnitude"])
        np.savez(out / f"{cap.name}.npz", **tab)
        acts = [np.bincount(tab[k].ravel().astype(int), minlength=6).tolist() for k in ("d1", "d2", "d3")]
        summary[cap.name] = dict(action_counts_by_decision_unweighted_nodes=acts,
                                 content_digest=content_digest(tab),
                                 wall_seconds=time.perf_counter() - t0)
        print(cap.name, acts, flush=True)
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs" / "tables_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
