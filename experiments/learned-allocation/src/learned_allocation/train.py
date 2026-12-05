"""Matched training of arm R (recorded only) and arm I (recorded + imagined).

Both arms use: the same actor architecture and initial parameters (same seed),
the same optimizer and hyper-parameters, the same anchor sequence (drawn from
a generator used for nothing else), the same batch size, number of updates,
rows per update, warm-up length and horizon, and the same dollar-P&L objective
through the exact ledger. The only difference: in arm I a fraction of rows
(drawn from a *separate* generator) has its continuation steps
``>= imagine_from_step`` replaced by world-model simulations anchored at the
real training state. The first ``imagine_from_step`` steps of every row stay
recorded and shared.

Training never reads sessions at or after ``train_end`` (hard slice).
Gradient: pathwise (direct policy gradient) through price-taking marks and
exact fees, including the feedback of earlier actions into later book inputs.
No critic.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field

import torch

from .actor import Actor, build_actor, param_hash
from .features import windows_at
from .rollout import rollout
from .world_model import WorldModel


@dataclass(frozen=True)
class TrainConfig:
    lookback: int = 5
    hidden: int = 32
    feature_scale: float = 50.0
    horizon: int = 2
    warmup: int = 5
    batch: int = 64
    updates: int = 300
    lr: float = 3e-3
    grad_clip: float = 1.0
    fee_rate: float = 0.001
    initial_cash: float = 10_000.0
    imagined_fraction: float = 0.0
    imagine_from_step: int = 1
    seed: int = 0
    log_every: int = 25

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Budget:
    updates: int = 0
    rows: int = 0
    recorded_steps: int = 0
    imagined_steps: int = 0
    scheduled_imagined_rows: int = 0  # rows drawn for imagination by the mask
    imagined_rows: int = 0  # rows actually replaced (anchor had an admissible snapshot)
    scheduled_imagined_steps: int = 0
    warmup_steps: int = 0
    actor_calls: int = 0
    optimizer_steps: int = 0

    def matched_fields(self) -> dict:
        """Fields that must be identical between arms."""
        return {
            "updates": self.updates,
            "rows": self.rows,
            "total_rollout_steps": self.recorded_steps + self.imagined_steps,
            "warmup_steps": self.warmup_steps,
            "actor_calls": self.actor_calls,
            "optimizer_steps": self.optimizer_steps,
        }


@dataclass
class TrainResult:
    arm: str
    actor: Actor
    config: TrainConfig
    budget: Budget
    init_hash: str
    final_hash: str
    anchors_sha256: str
    imagined_rows_sha256: str
    history: list = field(default_factory=list)
    optimizer_seconds: float = 0.0  # wall time of the actor training loop (incl. imagination draws)
    imagination_seconds: float = 0.0  # wall time inside world.imagine only


def anchor_bounds(cfg: TrainConfig, train_end: int) -> tuple[int, int]:
    """Inclusive range of decision steps usable as training anchors."""
    lo = cfg.lookback + 1 + cfg.warmup
    hi = train_end - cfg.horizon  # last recorded outcome session = hi + H - 1 = train_end - 1
    if hi < lo:
        raise ValueError("training window too short for lookback + warmup + horizon")
    return lo, hi


def train_policy(X: torch.Tensor, train_end: int, cfg: TrainConfig, arm: str, world: WorldModel | None = None) -> TrainResult:
    if arm not in ("R", "I"):
        raise ValueError("arm must be 'R' or 'I'")
    if arm == "I" and cfg.imagined_fraction > 0:
        if world is None:
            raise ValueError("arm I with imagined_fraction > 0 needs a world model")
        if any(s.cutoff > train_end for s in world.snapshots):
            raise ValueError("world-model snapshot fitted beyond train_end")
    if not 0 <= cfg.imagine_from_step <= cfg.horizon:
        raise ValueError("imagine_from_step must be in [0, horizon]")
    X_train = X[:train_end].clone()  # nothing at/after train_end is visible
    N = X_train.shape[1]
    L, H, W, B = cfg.lookback, cfg.horizon, cfg.warmup, cfg.batch
    lo, hi = anchor_bounds(cfg, train_end)

    actor = build_actor(cfg.seed, lookback=L, hidden=cfg.hidden, feature_scale=cfg.feature_scale)
    init_hash = param_hash(actor)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    g_anchor = torch.Generator().manual_seed(cfg.seed)
    g_imag = torch.Generator().manual_seed(cfg.seed + 7919)
    anchors_h = hashlib.sha256()
    imag_h = hashlib.sha256()
    budget = Budget()
    history = []
    steps_H = torch.arange(H)
    steps_W = torch.arange(W)

    t_train0 = time.perf_counter()
    t_imag = 0.0
    for u in range(cfg.updates):
        k = torch.randint(lo, hi + 1, (B,), generator=g_anchor)
        anchors_h.update(k.numpy().tobytes())
        cash = torch.full((B,), cfg.initial_cash, dtype=torch.float64)
        values = torch.zeros((B, N), dtype=torch.float64)
        if W > 0:
            with torch.no_grad():
                start = k - W
                wtr = rollout(actor, windows_at(X_train, start, L), X_train[start.unsqueeze(-1) + steps_W], cash, values, cfg.fee_rate)
                cash, values = wtr.cash, wtr.values
        win = windows_at(X_train, k, L)
        real = X_train[k.unsqueeze(-1) + steps_H]
        imagined = torch.zeros(B, dtype=torch.bool)
        shocks = real
        if arm == "I":
            mask = torch.rand(B, generator=g_imag, dtype=torch.float64) < cfg.imagined_fraction
            if cfg.imagined_fraction > 0:
                t0 = time.perf_counter()
                shocks, imagined = world.imagine(k, win, real, mask, cfg.imagine_from_step, g_imag)
                t_imag += time.perf_counter() - t0
            budget.scheduled_imagined_rows += int(mask.sum()) if cfg.imagined_fraction > 0 else 0
        imag_h.update(imagined.numpy().tobytes())
        tr = rollout(actor, win, shocks, cash.detach(), values.detach(), cfg.fee_rate)
        pnl = tr.end_value - tr.start_value
        loss = -pnl.mean() / cfg.initial_cash
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
        opt.step()

        n_imag_rows = int(imagined.sum())
        budget.updates += 1
        budget.rows += B
        budget.imagined_steps += n_imag_rows * (H - cfg.imagine_from_step)
        budget.imagined_rows += n_imag_rows
        budget.recorded_steps += B * H - n_imag_rows * (H - cfg.imagine_from_step)
        budget.warmup_steps += B * W
        budget.actor_calls += W + H
        budget.optimizer_steps += 1
        if (u + 1) % cfg.log_every == 0 or u == 0:
            history.append({"update": u + 1, "mean_pnl_dollars": float(pnl.detach().mean()), "mean_fees": float(tr.fees.detach().mean()),
                            "imagined_rows": n_imag_rows})

    t_train = time.perf_counter() - t_train0
    budget.scheduled_imagined_steps = budget.scheduled_imagined_rows * (H - cfg.imagine_from_step)
    for p in actor.parameters():
        p.requires_grad_(False)
    actor.eval()
    return TrainResult(arm=arm, actor=actor, config=cfg, budget=budget, init_hash=init_hash, final_hash=param_hash(actor),
                       anchors_sha256=anchors_h.hexdigest(), imagined_rows_sha256=imag_h.hexdigest(), history=history,
                       optimizer_seconds=t_train, imagination_seconds=t_imag)
