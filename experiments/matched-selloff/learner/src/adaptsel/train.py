"""Matched trainer: R (recorded), I (recorded + conditional 2-step terminal branches),
U (recorded + unconditional 2-step terminal branches). Identical actor init, optimizer,
draws, warm-up procedure, budget and after-fee whole-account dollar objective."""

from __future__ import annotations

import time

import numpy as np
import torch

from .actor_torch import TorchActor, params_hash
from .branches import graded_inputs, recorded_step_inputs
from .ledger_torch import ledger_step

T = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731


class NonFiniteError(RuntimeError):
    pass


def action_stats(a: torch.Tensor, cash: torch.Tensor, values: torch.Tensor) -> dict:
    a = a.detach()
    V = cash.detach() + values.detach().sum(-1)
    eq = a[:, 0] * values.detach().sum(-1) / V + a[:, 2:].sum(-1)
    return {"hold_exact": int((a[:, 0] == 1.0).sum()), "cash_exact": int((a[:, 1] == 1.0).sum()),
            "keep_zero": int((a[:, 0] == 0.0).sum()), "cash_zero": int((a[:, 1] == 0.0).sum()),
            "stock_nonzero": int((a[:, 2:] > 0).sum()), "single_stock_vertex": int((a[:, 2:] == 1.0).any(-1).sum()),
            "equity_sum": float(eq.sum()), "max_stock_sum": float(a[:, 2:].max(-1).values.sum()), "n": int(a.shape[0])}


def _acc(tot: dict, d: dict):
    for k, v in d.items():
        tot[k] = tot.get(k, 0) + v


def warmup_books(actor, X, F, ep, k0, cfg):
    """$10k cash at decision first_decision; current policy (no grad) on recorded sessions to k0-1."""
    B = len(ep)
    cash = torch.full((B,), cfg.initial_cash, dtype=torch.float64)
    values = torch.zeros((B, cfg.n_stocks), dtype=torch.float64)
    steps = 0
    with torch.no_grad():
        for d in range(cfg.first_decision, int(k0.max())):
            rows = np.flatnonzero(d < k0)
            if len(rows) == 0:
                continue
            lw, cm, sh = recorded_step_inputs(X, F, ep[rows], np.full(len(rows), d), cfg.lookback)
            r = torch.as_tensor(rows)
            a = actor(T(lw), T(cm), cash[r], values[r])
            res = ledger_step(cash[r], values[r], a, T(sh[..., 0]), T(sh[..., 1]), cfg.fee_rate)
            cash[r] = res.cash
            values[r] = res.values
            steps += len(rows)
    return cash, values, steps


def train_arm(arm: str, seed: int, cfg, X, S, F, world, draws, log=None) -> dict:
    if arm not in ("R", "I", "U"):
        raise ValueError(arm)
    if arm != "R" and world is None:
        raise ValueError("I/U need the empirical world")
    actor = TorchActor(seed, cfg.hidden, cfg.head_init_std, cfg.feature_scale)
    init_hash = params_hash(actor.numpy_params())
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps)
    budget = {"updates": 0, "rows": 0, "graded_transitions": 0, "recorded_graded_transitions": 0,
              "synthetic_transitions": 0, "replaced_rows": 0, "scheduled_mask_rows": 0, "warmup_transitions": 0,
              "optimizer_steps": 0, "world_draws": 0}
    hist, act_tot = [], {}
    gnorms, clipped, nonfinite = [], 0, 0
    sat = {}
    world_cpu = 0.0
    synth_idx = []
    synth_dist = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    for u in range(cfg.updates):
        ep, k0, mask, uni = draws["ep"][u], draws["k0"][u], draws["mask"][u], draws["u"][u]
        cash, values, wsteps = warmup_books(actor, X, F, ep, k0, cfg)
        c0 = time.process_time()
        lw, cm, sh, info = graded_inputs(X, S, F, ep, k0, mask, uni, world, arm, cfg.horizon, cfg.n_synthetic_tail,
                                         cfg.lookback)
        if arm != "R":
            world_cpu += time.process_time() - c0
            synth_idx.extend(np.concatenate(info["idx"]).tolist() if info["idx"] else [])
            if info["dist"]:
                synth_dist.append(np.concatenate(info["dist"]))
        lw, cm, sh = T(lw), T(cm), T(sh)
        start = cash + values.sum(-1)
        fees = torch.zeros_like(start)
        want_diag = (u % cfg.diag_every == 0) or (u == cfg.updates - 1)
        dg = {} if want_diag else None
        for j in range(cfg.horizon):
            a = actor(lw[:, j], cm[:, j], cash, values, diag=dg)
            _acc(act_tot, action_stats(a, cash, values))
            res = ledger_step(cash, values, a, sh[:, j, :, 0], sh[:, j, :, 1], cfg.fee_rate)
            cash, values = res.cash, res.values
            fees = fees + res.fill.fee
        pnl = cash + values.sum(-1) - start
        loss = -pnl.mean() / cfg.initial_cash
        if not torch.isfinite(loss):
            nonfinite += 1
            raise NonFiniteError(f"{arm}{seed}: nonfinite loss at update {u}")
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip_norm))
        if not np.isfinite(gn):
            nonfinite += 1
            raise NonFiniteError(f"{arm}{seed}: nonfinite gradient at update {u}")
        gnorms.append(gn)
        clipped += int(gn > cfg.grad_clip_norm)
        opt.step()
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise NonFiniteError(f"{arm}{seed}: nonfinite parameter after update {u}")
        B = len(ep)
        budget["updates"] += 1
        budget["rows"] += B
        budget["graded_transitions"] += B * cfg.horizon
        budget["synthetic_transitions"] += info["synthetic_transitions"]
        budget["recorded_graded_transitions"] += B * cfg.horizon - info["synthetic_transitions"]
        budget["replaced_rows"] += info["replaced_rows"]
        budget["scheduled_mask_rows"] += int(mask.sum())
        budget["warmup_transitions"] += wsteps
        budget["optimizer_steps"] += 1
        budget["world_draws"] += info["synthetic_transitions"]
        if want_diag:
            for k, v in dg.items():
                sat.setdefault(k, []).append(float(np.mean(v)))
            rec = {"update": u + 1, "mean_pnl": float(pnl.detach().mean()), "mean_fees": float(fees.detach().mean()),
                   "grad_norm_preclip": gn, "start_value_mean": float(start.mean())}
            hist.append(rec)
            if log:
                log(f"{arm}{seed} u{u + 1}: pnl {rec['mean_pnl']:.2f} fees {rec['mean_fees']:.2f} gn {gn:.3g}")
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    params = actor.numpy_params()
    n = act_tot.get("n", 1)
    diag = {
        "grad_norm_preclip": {"min": float(np.min(gnorms)), "median": float(np.median(gnorms)),
                              "max": float(np.max(gnorms)), "clipped_updates": clipped},
        "nonfinite_events": nonfinite,
        "graded_actions": {"n": n, "hold_exact_frac": act_tot["hold_exact"] / n, "cash_exact_frac": act_tot["cash_exact"] / n,
                           "keep_zero_frac": act_tot["keep_zero"] / n, "cash_zero_frac": act_tot["cash_zero"] / n,
                           "mean_nonzero_stocks": act_tot["stock_nonzero"] / n,
                           "single_stock_vertex_frac": act_tot["single_stock_vertex"] / n,
                           "mean_announced_equity": act_tot["equity_sum"] / n, "mean_max_stock_weight": act_tot["max_stock_sum"] / n},
        "tanh_saturation_frac_abs_gt_0.99": {k: {"first": v[0], "last": v[-1], "max": float(np.max(v))} for k, v in sat.items()},
        "param_abs_max": float(max(np.abs(p).max() for p in params.values())),
    }
    if synth_idx:
        o = world.outcomes[np.asarray(synth_idx)]
        m = (o[..., 0] + o[..., 1]).mean(-1)
        diag["synthetic_draws"] = {"n": len(synth_idx), "unique_dates": int(len(set(synth_idx))),
                                   "frac_ew_logret_below_-0.015": float((m < -0.015).mean()),
                                   "mean_ew_logret": float(m.mean()), "std_ew_logret": float(m.std())}
        if synth_dist:
            dd = np.concatenate(synth_dist)
            diag["synthetic_draws"]["knn_dist"] = {"median": float(np.median(dd)), "p95": float(np.quantile(dd, 0.95)),
                                                   "max": float(dd.max())}
    return {"arm": arm, "seed": seed, "name": f"{arm}{seed}", "params": params, "init_hash": init_hash,
            "final_hash": params_hash(params), "draws_sha256": draws["sha256"], "budget": budget, "history": hist,
            "diagnostics": diag, "cpu_seconds": cpu, "wall_seconds": wall, "world_cpu_seconds": world_cpu}
