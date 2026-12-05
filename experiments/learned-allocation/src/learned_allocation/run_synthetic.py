"""Synthetic smoke / positive-control run: R vs I on an invented market.

Example (from experiments/learned-allocation):

    PYTHONPATH=src python -m learned_allocation.run_synthetic --scenario planted_signal --out <dir outside repo>

Writes ``report.json`` and frozen checkpoints ``actor_R.pt`` / ``actor_I.pt``
into ``--out``. Synthetic only; results say nothing about any real market.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .adapter import save_checkpoint
from .evaluate import cash_policy, evaluate, ew_buy_and_hold_policy, ew_rebalanced_policy, frozen_actor_policy
from .synthetic import MarketSpec, generate_market
from .train import TrainConfig, train_policy
from .world_model import WorldModel, WorldModelConfig

SCENARIOS = {
    "noise": dict(),
    "drift_up": dict(body_drift=0.002),
    "drift_down": dict(body_drift=-0.002),
    "planted_signal": dict(lag_body_beta=0.4),
    "volatility_regimes": dict(vol_persistence=0.97, vol_of_vol=0.08, lag_body_beta=0.2),
}

SRC_DIR = Path(__file__).resolve().parent


def source_hashes() -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC_DIR.glob("*.py"))}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="planted_signal")
    ap.add_argument("--out", required=True)
    ap.add_argument("--market-seed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sessions", type=int, default=1000)
    ap.add_argument("--n-stocks", type=int, default=5)
    ap.add_argument("--train-end", type=int, default=700)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=2)
    ap.add_argument("--imagined-fraction", type=float, default=0.5)
    ap.add_argument("--imagine-from-step", type=int, default=1)
    ap.add_argument("--refit-every", type=int, default=100)
    ap.add_argument("--first-cutoff", type=int, default=200)
    ap.add_argument("--mean-shrink", type=float, default=1.0)
    ap.add_argument("--fee-rate", type=float, default=0.001)
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    spec = MarketSpec(n_sessions=args.n_sessions, n_stocks=args.n_stocks, seed=args.market_seed, **SCENARIOS[args.scenario])
    mkt = generate_market(spec)
    X = torch.from_numpy(mkt.X)
    data_sha = hashlib.sha256(np.ascontiguousarray(mkt.X).tobytes()).hexdigest()

    cfg_R = TrainConfig(updates=args.updates, batch=args.batch, horizon=args.horizon, seed=args.seed,
                        imagine_from_step=args.imagine_from_step, fee_rate=args.fee_rate)
    cfg_I = replace(cfg_R, imagined_fraction=args.imagined_fraction)
    wm_cfg = WorldModelConfig(lookback=cfg_R.lookback, mean_shrink=args.mean_shrink, seed=args.seed)
    cutoffs = list(range(args.first_cutoff, args.train_end + 1, args.refit_every))
    t0 = time.perf_counter()
    world = WorldModel.fit_schedule(X[:args.train_end], cutoffs, wm_cfg)
    world_fit_seconds = time.perf_counter() - t0

    res_R = train_policy(X, args.train_end, cfg_R, "R")
    res_I = train_policy(X, args.train_end, cfg_I, "I", world=world)

    L = cfg_R.lookback
    start, end = args.train_end, args.n_sessions
    evals = {}
    for name, res in (("R", res_R), ("I", res_I)):
        evals[name] = evaluate(frozen_actor_policy(res.actor), X, start, end, L, name=name, fee_rate=args.fee_rate, actor=res.actor).summary()
    for name, pol in (("cash", cash_policy), ("ew_buy_and_hold", ew_buy_and_hold_policy), ("ew_rebalanced", ew_rebalanced_policy)):
        evals[name] = evaluate(pol, X, start, end, L, name=name, fee_rate=args.fee_rate).summary()

    ck = {arm: save_checkpoint(r.actor, out / f"actor_{arm}.pt", meta={"arm": arm, "config": r.config.to_dict()})
          for arm, r in (("R", res_R), ("I", res_I))}
    report = {
        "synthetic_only": True,
        "scenario": args.scenario,
        "market_spec": spec.to_dict(),
        "synthetic_X_sha256": data_sha,
        "split": {"train_sessions": [0, args.train_end], "eval_decisions": [start, end]},
        "world_model": {"config": wm_cfg.__dict__, "cutoffs": cutoffs,
                        "snapshots": [{"cutoff": s.cutoff, "bank_size": int(s.bank.shape[0]), "final_nll": s.final_nll,
                                       "sha256": s.sha256} for s in world.snapshots],
                        "fit_optimizer_steps": wm_cfg.epochs * len(world.snapshots),
                        "fit_seconds": world_fit_seconds},
        "arms": {name: {"config": r.config.to_dict(), "budget": r.budget.__dict__, "matched_budget": r.budget.matched_fields(),
                        "init_param_sha256": r.init_hash, "final_param_sha256": r.final_hash, "checkpoint_param_sha256": ck[name],
                        "anchors_sha256": r.anchors_sha256, "imagined_rows_sha256": r.imagined_rows_sha256,
                        "actor_optimizer_steps": r.budget.optimizer_steps,
                        "optimizer_seconds": r.optimizer_seconds, "imagination_seconds": r.imagination_seconds,
                        "history": r.history} for name, r in (("R", res_R), ("I", res_I))},
        "evaluation": evals,
        "source_sha256": source_hashes(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = main()
    for k, v in rep["evaluation"].items():
        print(f"{k:16s} end=${v['ending_value']:.2f} pnl=${v['net_pnl']:.2f} fees=${v['total_fees']:.2f} "
              f"mdd={v['max_drawdown']:.4f} expo={v['mean_exposure']:.3f} zero={v['frac_steps_zero_stock']:.2f} "
              f"keep={v['frac_steps_keep_only']:.2f} names={v['mean_names_held']:.2f}")
