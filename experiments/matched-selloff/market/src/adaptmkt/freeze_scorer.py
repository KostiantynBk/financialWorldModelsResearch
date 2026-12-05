"""Prefreeze the scorer BEFORE any fit: source hashes, comparator parameters (vol target from the
fit library only), trace spec, capsule/obs API and the release schema run_eval will demand.

Usage: python -I src/adaptmkt/freeze_scorer.py <adapt_market_dir> [--tests-passed "<summary>"]
Non-overwriting: receipts/scorer_prefreeze.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adaptmkt import comparators as cmp  # noqa: E402
from adaptmkt import run_eval  # noqa: E402

API = {
    "action": "dict keep[B] in [0,1], w_cash[B] >= 0, w[B,5] >= 0, w_cash+sum(w)=1 (|resid|<=1e-9, else "
              "rejected); optional raw[B,m] recorded. Sleeve semantics: keep kappa of every share and of "
              "cash in kind, rest (1-kappa)V reallocated with exact 10bp fee on traded stock notional.",
    "obs": "open_win, close_win [B,W,5] = sessions k-W..k-1 (W fixed per capsule, 1..12, default 12); "
           "shares[B,5], cash[B], stock_value_prevclose[B,5], nav_prevclose[B]. Nothing else.",
    "capsule": "dir with manifest.json {policy_id, treatment R|I|U|D, seed, entry 'file.py:load', window, "
               "files{relpath: sha256}, training_mean_announced_equity (I only)}; load(capsule_dir)->obj; "
               "obj.act(obs)->dict. NumPy only; deterministic; batched.",
    "isolation": "python -I -B subprocess; audit hook blocks network/subprocess/writes/reads of the scorer "
                 "folder; byte-identical observations deduplicated -> identical actions.",
    "announced_equity": "1 - keep*cashweight_prevclose - (1-keep)*w_cash",
    "release_schema": "JSON {external_evaluation_released: true, protocol_sha256, "
                      "scorer_prefreeze_receipt_sha256, capsules: [{policy_id, path, manifest_sha256}]}",
}
REPORTING = {
    "per_policy_branch": "mean final NAV, net P&L, postshock P&L (from close tau), preshock P&L, MDD "
                         "(frac of running peak and $; marks 10k, then open-pre, open-post, close each decision; "
                         "mean and worst), fees, traded notional, turnover, exposure, HHI/max weight, announced "
                         "equity pre (tau-4..tau), tau+1, tau+2..tau+6 and changes; C branch at the same "
                         "positions shows generic drift to cash.",
    "primary": "0.5 P + 0.5 O per group; seeds averaged (paired) first",
    "bootstrap": "5000 resamples of whole groups, PCG64(49017), 90% percentile",
    "screen": "lower90(I-R)>25 AND lower90(I-U)>25 $/10k; mean primary MDD(I)-MDD(R) <= 1pp; mean O-branch "
              "I-R >= -50; else no demonstrated added benefit",
    "comparators_vs_I": "cash, bh_ew, volew, D, matched_ew (seed-paired), fixed_ew (seed-paired)",
    "crosschecks": "Decimal replay of every account; identity & self-financing residuals; prefix-equivalence "
                   "byte checks (all 5 through decision tau, 4 shocked through decision tau+1)",
}


def main(argv):
    root = os.path.abspath(argv[0])
    out = os.path.join(root, "receipts", "scorer_prefreeze.json")
    if os.path.exists(out):
        raise SystemExit("refusing to overwrite prefreeze receipt")
    tests = argv[argv.index("--tests-passed") + 1] if "--tests-passed" in argv else None
    with open(os.path.join(root, "receipts", "libraries_receipt.json"), "rb") as fh:
        lib = json.loads(fh.read().decode("utf-8"))
    fit_path = os.path.join(root, "libraries", "fit_library.npz")
    if run_eval.sha_file(fit_path) != lib["libraries"]["fit_library.npz"]["file_sha256"]:
        raise SystemExit("fit library hash mismatch")
    with np.load(fit_path, allow_pickle=False) as z:
        fit_close = z["close"]
    target = cmp.fit_target_vol(fit_close)
    src = {p: run_eval.sha_file(os.path.join(root, p)) for p in run_eval.FROZEN_SOURCES}
    test_dir = os.path.join(root, "tests")
    for name in sorted(os.listdir(test_dir)):
        if name.endswith(".py"):
            src[f"tests/{name}"] = run_eval.sha_file(os.path.join(test_dir, name))
    receipt = {
        "stage": "scorer prefreeze (before any fit; no evaluation generated)",
        "protocol_sha256": run_eval.PROTOCOL_SHA,
        "generator_freeze_receipt_sha256": run_eval.sha_file(os.path.join(root, "receipts", "generator_freeze.json")),
        "libraries_receipt_sha256": run_eval.sha_file(os.path.join(root, "receipts", "libraries_receipt.json")),
        "source_sha256": src,
        "comparator_params": {"target_vol": target, "lam": cmp.LAM, "warmup_sessions": cmp.WARM,
                              "target_rule": "median EWMA sigma over fit library (192 eps x decisions 12..71)",
                              "rebalance": "volew/matched/fixed: every decision keep=0 to e/5 each; bh: buy "
                                           "once at k=12 then keep=1; cash: keep=1",
                              "fixed_fallback": 0.5},
        "trace_spec": list(run_eval.TRACE_SPEC),
        "api": API, "reporting": REPORTING,
        "tests": tests, "numpy": np.__version__, "python": sys.version.split()[0],
        "eval_generated": False,
    }
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(json.dumps(receipt, indent=2))
    print("sha256", run_eval.sha_file(out))


if __name__ == "__main__":
    main(sys.argv[1:])
