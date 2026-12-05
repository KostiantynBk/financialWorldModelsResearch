"""Run the UCI weekly demo ledger. Official runs REQUIRE a matching freeze receipt.

Primary (common evaluation window): all strategies start with ``initial_cash`` at the
close of the last training week and fill from the first evaluation week's open.

  python -I scripts/run_demo.py --params PARAMS.json --train TRAIN.csv --eval EVAL.csv \
      --out OUTDIR --freeze FREEZE_RECEIPT.json \
      [--model NAME=path/to/model.py:factory ...] [--orders NAME=path/to/orders.json ...] \
      [--secondary-full] [--models-dir DIR --capsule CAPSULE.json --capsule-sha256 HEX]

``--models-dir`` loads ``active_models.weights(capsule, arm, opens, closes, tickers)``
(``../models``) and runs every arm in params["model_arms"] on the primary window.
``factory(train_panel)`` receives ONLY the training weeks and must return a policy
callable ``policy(ctx) -> "HOLD" | weights``. Order files follow uci-demo-orders/v1.
``--secondary-full`` adds separately labelled non-learned references over all weeks.

``--unfrozen-fabricated-test`` skips the freeze check but refuses any data dated
before 2090, so it can only ever touch fabricated panels.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from uci_ledger.baselines import cash_policy, ewh_policy, make_momentum_policy  # noqa: E402
from uci_ledger.data import (check_eval_start, combine_train_eval, large_move_flags,  # noqa: E402
                             load_panel, sha256_file)
from uci_ledger.engine import run_policy  # noqa: E402
from uci_ledger.model_adapter import code_hashes, load_active_models, make_arm_policy  # noqa: E402
from uci_ledger.orders import load_orders, order_file_policy, perturbation_audit  # noqa: E402
from uci_ledger.report import write_run  # noqa: E402

PARAM_KEYS = {"initial_cash", "fee_bps_per_side", "primary_baselines", "mom",
              "secondary_fullfile_baselines", "secondary_first_fill_index",
              "primary_eval_start_label", "split_flag_threshold", "model_arms",
              "expected_snapshot"}
SNAPSHOT_KEYS = {"train_weeks", "eval_weeks", "n_tickers", "total_rows", "exact_header"}


def check_snapshot(snap: dict, train_path: Path, eval_path: Path, train, evaluation) -> None:
    """Known-snapshot validation (protocol answer 5): counts and strict 4-column header."""
    if set(snap) != SNAPSHOT_KEYS:
        raise SystemExit(f"expected_snapshot keys must be exactly {sorted(SNAPSHOT_KEYS)}")
    for path in (train_path, eval_path):
        with open(path, encoding="utf-8-sig") as fh:
            header = [h.strip() for h in fh.readline().strip().split(",")]
        if header != snap["exact_header"]:
            raise SystemExit(f"{path}: header {header} != {snap['exact_header']}")
    got = dict(train_weeks=train.n_weeks, eval_weeks=evaluation.n_weeks,
               n_tickers=len(train.symbols),
               total_rows=(train.n_weeks + evaluation.n_weeks) * len(train.symbols))
    want = {k: snap[k] for k in got}
    if got != want:
        raise SystemExit(f"snapshot mismatch: got {got}, expected {want}")
FROZEN_DIRS = ("src", "scripts", "tests")


def source_hashes() -> dict[str, str]:
    out = {}
    for d in FROZEN_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            out[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return out


def check_freeze(receipt_path: Path) -> str:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    now = source_hashes()
    if receipt["source_sha256"] != now:
        diff = sorted(set(receipt["source_sha256"].items()) ^ set(now.items()))
        raise SystemExit(f"FREEZE MISMATCH, refusing to run: {diff}")
    return sha256_file(receipt_path)


def load_params(path: Path) -> dict:
    p = json.loads(path.read_text(encoding="utf-8"))
    if set(p) != PARAM_KEYS:
        raise SystemExit(f"params keys must be exactly {sorted(PARAM_KEYS)}; got {sorted(p)}")
    if set(p["mom"]) != {"lookback", "top", "weight_mode"}:
        raise SystemExit("mom params must be lookback, top, weight_mode")
    return p


def baseline(name: str, mom: dict):
    if name == "CASH":
        return cash_policy
    if name == "EWH":
        return ewh_policy
    if name == "MOM":
        return make_momentum_policy(mom["lookback"], mom["top"], mom["weight_mode"])
    raise SystemExit(f"unknown baseline {name}")


def load_factory(spec: str):
    path, _, attr = spec.rpartition(":")
    module_spec = importlib.util.spec_from_file_location(f"model_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return getattr(mod, attr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True, type=Path)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--unfrozen-fabricated-test", action="store_true")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--orders", action="append", default=[])
    ap.add_argument("--secondary-full", action="store_true")
    ap.add_argument("--models-dir", type=Path)
    ap.add_argument("--capsule", type=Path)
    ap.add_argument("--capsule-sha256")
    a = ap.parse_args(argv)

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    if a.freeze:
        freeze_sha = check_freeze(a.freeze)
    elif a.unfrozen_fabricated_test:
        freeze_sha = None
    else:
        raise SystemExit("refusing to run without --freeze (or --unfrozen-fabricated-test)")
    params = load_params(a.params)
    train, evaluation = load_panel(a.train), load_panel(a.eval)
    if freeze_sha is None and min(train.dates[0], evaluation.dates[0]).year < 2090:
        raise SystemExit("unfrozen mode only accepts fabricated panels dated >= 2090")
    check_eval_start(train, evaluation, params["primary_eval_start_label"])
    check_snapshot(params["expected_snapshot"], a.train, a.eval, train, evaluation)
    panel, first = combine_train_eval(train, evaluation)
    flags = large_move_flags(panel, params["split_flag_threshold"])
    if a.out.exists():
        raise SystemExit(f"output directory {a.out} already exists; refusing to overwrite")
    a.out.mkdir(parents=True)

    k = params["fee_bps_per_side"] / 10_000.0
    cash0 = float(params["initial_cash"])
    primary = dict(first_fill=first, initial_cash=cash0, fee_rate=k, label="primary_eval_window")
    results, inputs = [], {}
    for name in params["primary_baselines"]:
        results.append(run_policy(panel, baseline(name, params["mom"]), name=name, **primary))
    policy_factories = {n: (lambda n=n: baseline(n, params["mom"]))
                        for n in params["primary_baselines"]}
    if a.models_dir:
        if not (a.capsule and a.capsule_sha256):
            raise SystemExit("--models-dir needs --capsule and --capsule-sha256")
        am = load_active_models(a.models_dir)
        capsule = am.load_capsule(a.capsule, expected_sha256=a.capsule_sha256)
        inputs["capsule"] = sha256_file(a.capsule)
        inputs["model_code"] = code_hashes(a.models_dir)
        for arm in params["model_arms"]:
            pol = make_arm_policy(am, capsule, arm)
            policy_factories[arm] = (lambda pol=pol: pol)
            results.append(run_policy(panel, pol, name=arm, **primary))
    for spec in a.model:
        name, _, target = spec.partition("=")
        factory = load_factory(target)
        policy = factory(train)  # training weeks only
        inputs[f"model:{name}"] = sha256_file(target.rpartition(":")[0])
        results.append(run_policy(panel, policy, name=name, **primary))
    for spec in a.orders:
        name, _, path = spec.partition("=")
        doc = load_orders(path)
        inputs[f"orders:{name}"] = sha256_file(path)
        results.append(run_policy(panel, order_file_policy(doc, panel, first), name=name, **primary))
    if a.secondary_full:
        sec = dict(first_fill=params["secondary_first_fill_index"], initial_cash=cash0,
                   fee_rate=k, label="secondary_fullfile_nonlearned",
                   allow_pre_history_start=params["secondary_first_fill_index"] == 0)
        for name in params["secondary_fullfile_baselines"]:
            results.append(run_policy(panel, baseline(name, params["mom"]),
                                      name=f"FULL_{name}", **sec))

    names = [r.name for r in results]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate strategy names {names}")
    for r in results:
        write_run(r, a.out)
    audit_kw = dict(first_fill=first, initial_cash=cash0, fee_rate=k)
    clock_audit = {n: perturbation_audit(panel, f, **audit_kw) for n, f in policy_factories.items()}
    (a.out / "review_flags.json").write_text(json.dumps(dict(
        large_move_threshold=params["split_flag_threshold"], large_moves=flags,
        perturbation_clock_audit=clock_audit), indent=1) + "\n", encoding="utf-8")
    if flags:
        print(f"WARNING: {len(flags)} large-move flags; review before reporting", file=sys.stderr)
    if any(clock_audit.values()):
        print("WARNING: perturbation clock audit found decision changes", file=sys.stderr)
    cols = ["name", "label", "first_fill_date", "last_mark_date", "n_weeks", "final_value",
            "net_profit", "total_return", "log_return", "max_drawdown", "total_fees",
            "buy_notional", "sell_notional", "turnover_over_initial",
            "mean_close_equity_exposure", "mean_postfill_equity_exposure",
            "mean_postfill_equity_dollars", "max_close_single_weight", "n_target_decisions",
            "n_hold_decisions", "n_weeks_with_trades"]
    with open(a.out / "results_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in results:
            w.writerow([repr(r.summary[c]) if isinstance(r.summary[c], float) else r.summary[c]
                        for c in cols])
    manifest = dict(
        started_utc=started, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        freeze_receipt_sha256=freeze_sha, unfrozen_fabricated_test=freeze_sha is None,
        params=params, params_sha256=sha256_file(a.params),
        train=dict(path=str(a.train), sha256=train.source_sha256, weeks=train.n_weeks,
                   first=train.dates[0].isoformat(), last=train.dates[-1].isoformat()),
        eval=dict(path=str(a.eval), sha256=evaluation.source_sha256, weeks=evaluation.n_weeks,
                  first=evaluation.dates[0].isoformat(), last=evaluation.dates[-1].isoformat()),
        symbols=list(panel.symbols), strategy_inputs=inputs, source_sha256=source_hashes(),
        python=platform.python_version(), numpy=np.__version__,
        strategies=names, week_labels=[d.isoformat() for d in panel.dates],
        primary_first_fill_label=panel.dates[first].isoformat(),
        n_large_move_flags=len(flags),
        clock_audit_clean=not any(clock_audit.values()),
        review_required=bool(flags) or any(clock_audit.values()),
    )
    (a.out / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                             encoding="utf-8")
    print(json.dumps({r.name: round(r.summary["final_value"], 6) for r in results}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
