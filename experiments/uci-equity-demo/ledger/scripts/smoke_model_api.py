"""Fabricated-only smoke test of the model author's real inference code via the adapter.

  python -I scripts/smoke_model_api.py --models-dir PATH/TO/uci_models

Builds a fabricated 2099 panel (30 invented tickers), fits a throwaway capsule with the
model author's own ``fit_q1.fit_all`` on the fabricated Q1 weeks only, runs DIRECT /
REPLAY / IMAGINE through the ledger and perturbation audit, and cross-checks the ledger
fill solver against the model author's ``uci_core.solve_post_cost_nav``. Touches no
real price rows and no real capsule.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from uci_ledger.data import panel_from_rows  # noqa: E402
from uci_ledger.engine import run_policy  # noqa: E402
from uci_ledger.ledger import solve_post_cost_value  # noqa: E402
from uci_ledger.model_adapter import ARMS, load_active_models, make_arm_policy  # noqa: E402
from uci_ledger.orders import perturbation_audit  # noqa: E402


def fabricated(n_sym=30, n_weeks=25, seed=11):
    rng = np.random.default_rng(seed)
    syms = [f"T{i:02d}" for i in range(n_sym)]
    dates = [dt.date(2099, 1, 9) + dt.timedelta(days=7 * i) for i in range(n_weeks)]
    price = 20 + rng.uniform(0, 60, n_sym)
    rows = []
    for d in dates:
        o = price * np.exp(rng.normal(0, 0.01, n_sym))
        c = o * np.exp(rng.normal(0.002, 0.04, n_sym))
        price = c
        rows += [[d.isoformat(), s, f"{a:.2f}", f"{b:.2f}"] for s, a, b in zip(syms, o, c)]
    return panel_from_rows(["date", "stock", "open", "close"], rows, source="fabricated-smoke")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True, type=Path)
    a = ap.parse_args()
    am = load_active_models(a.models_dir)
    import fit_q1  # noqa: E402  (sibling of active_models, on sys.path via the adapter)
    import uci_core  # noqa: E402

    panel = fabricated()
    first = 12
    q1 = panel.slice_weeks(0, first)
    cap, _summ, _arr = fit_q1.fit_all([d.isoformat() for d in q1.dates], list(q1.symbols),
                                      np.array(q1.opens), np.array(q1.closes))
    cap = json.loads(json.dumps(cap))  # same JSON round-trip as a saved capsule
    report = {}
    kw = dict(first_fill=first, initial_cash=10_000.0, fee_rate=0.001)
    for arm in ARMS:
        pol = make_arm_policy(am, cap, arm)
        r = run_policy(panel, pol, name=arm, label="smoke", **kw)
        audit = perturbation_audit(panel, lambda pol=pol: pol, **kw)
        report[arm] = dict(final_value=r.summary["final_value"],
                           n_target=r.summary["n_target_decisions"],
                           mean_postfill_exposure=r.summary["mean_postfill_equity_exposure"],
                           clock_audit_problems=len(audit))
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(500):
        n = int(rng.integers(1, 8))
        old = rng.uniform(0, 3000, n) * (rng.random(n) < 0.7)
        cash = float(rng.uniform(0, 3000))
        w = rng.dirichlet(np.ones(n)) * rng.choice([0.0, 0.4, 1.0])
        V = cash + float(old.sum())
        mine = solve_post_cost_value(V, w, old, 0.001)
        theirs = float(uci_core.solve_post_cost_nav(V, w, old, 0.001))
        worst = max(worst, abs(mine - theirs) / V)
    report["fill_solver_max_rel_diff_vs_model_author"] = worst
    print(json.dumps(report, indent=1))
    ok = all(report[a]["clock_audit_problems"] == 0 and report[a]["n_target"] == 13 for a in ARMS)
    return 0 if ok and worst < 1e-10 else 1


if __name__ == "__main__":
    raise SystemExit(main())
