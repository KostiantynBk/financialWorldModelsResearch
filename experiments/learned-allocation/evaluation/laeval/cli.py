"""Synthetic-only command-line runner.

    python -m laeval.cli --seed 7 --stocks 5 --decisions 20 [--out report.json]
    python -m laeval.cli --seed 7 --policy R=pkg.mod:make_policy [--out ...]
    python -m laeval.cli --learned-run <run dir with report.json, actor_R.pt, actor_I.pt> [--out ...]

Always includes the CASH and EW_BUY_HOLD comparison books. ``--policy NAME=module:factory``
imports ``factory`` and calls it with no arguments to obtain a fresh frozen policy
for that book (user plugin code is imported and run as-is; it is NOT sandboxed).
``--panel`` (raw price-file import) is disabled in this release and raises before the
path is touched. Only ``synthetic-only`` panels are accepted. Prints the per-book
summaries; the full per-date/order trace goes to ``--out`` if given.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from .baselines import CashBook, EqualWeightBuyAndHold
from .panel import RAW_FILE_IMPORT_DISABLED, PanelError, invented_panel
from .runner import run_books


def _load_policy(spec: str):
    name, _, target = spec.partition("=")
    mod, _, attr = target.partition(":")
    if not name or not mod or not attr:
        raise SystemExit(f"--policy must be NAME=module:factory, got {spec!r}")
    return name, getattr(importlib.import_module(mod), attr)()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", help="DISABLED in this release: raw price-file import raises")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stocks", type=int, default=5)
    ap.add_argument("--decisions", type=int, default=20)
    ap.add_argument("--policy", action="append", default=[])
    ap.add_argument("--first-decision", type=int, default=1)
    ap.add_argument("--learned-run", help="synthetic learned_allocation run directory (frozen R/I)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.panel is not None:  # release guard: reject before any use of the given path
        raise PanelError(RAW_FILE_IMPORT_DISABLED)
    if a.learned_run:
        if a.policy:
            raise SystemExit("--learned-run takes its invented panel and policies from the run directory")
        from .adapter_learned_allocation import evaluate_run_dir
        report = evaluate_run_dir(a.learned_run)
    else:
        panel = invented_panel(a.seed, a.stocks, a.decisions)
        books = [("CASH", CashBook()), ("EW_BUY_HOLD", EqualWeightBuyAndHold())]
        books += [_load_policy(s) for s in a.policy]
        report = run_books(panel, books, first_decision=a.first_decision)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print(report["banner"])
    print(json.dumps({"panel_sha256": report["panel_sha256"], "provenance": report["provenance"],
                      "books": {b["name"]: {k: b["summary"][k] for k in (
                          "ending_usd", "net_pnl_usd", "total_fees_usd", "traded_notional_usd",
                          "max_decline_from_initial_usd", "mean_exposure_close",
                          "float64_crosscheck_max_abs_diff_usd")} for b in report["books"]}},
                     indent=1))
    if "learned_allocation" in report:
        print(json.dumps(report["learned_allocation"]["ending_value_crosscheck"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
