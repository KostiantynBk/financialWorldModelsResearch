"""Complete locked configuration (no validation selection, no sweeps)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

PLAN_SHA256 = "c187009e5b88c77d3b8011c6841da08546d99a2b26b8fea978e3cb7a78c50be6"


@dataclass(frozen=True)
class Config:
    # episode geometry (from the plan)
    n_sessions: int = 72
    n_stocks: int = 5
    first_decision: int = 12          # cash $10k after close 11; decisions 12..71 before open k
    last_decision: int = 71
    initial_cash: float = 10_000.0
    fee_rate: float = 0.001           # 10 bp per side on actual net stock dollars traded
    # actor
    hidden: int = 32
    head_init_std: float = 1e-3
    feature_scale: float = 50.0       # must equal adapt_policy_np.FEATURE_SCALE
    lookback: int = 5                 # must equal adapt_policy_np.LOOKBACK
    # training (identical for R, I, U)
    seeds: tuple = (17, 29, 53)
    arms: tuple = ("R", "I", "U")
    updates: int = 192
    batch: int = 48
    horizon: int = 20                 # graded decision transitions per example
    n_synthetic_tail: int = 2         # I/U replace only the LAST two transitions
    synthetic_fraction_exact: float = 0.5   # exactly batch/2 rows per update (common mask)
    lr: float = 3e-3
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    grad_clip_norm: float = 1.0
    draw_namespace: int = 61017       # SeedSequence([seed, draw_namespace]) -> anchors, mask, uniforms
    warmup: str = "recorded_from_first_decision"  # $10k cash at decision 12, current policy (no grad) on recorded sessions to k0-1
    diag_every: int = 16
    # empirical world (fit library only)
    knn_k: int = 32
    world_outcome_sessions: tuple = (12, 71)   # outcome session t, key = common features after t-1
    # direct comparator (fit library only)
    direct_horizon: int = 5           # forecast log(close_{k+4}/open_k)
    direct_ridge_lambda: float = 1000.0
    direct_solver_iters: int = 1000
    direct_fit_decisions: tuple = (12, 67)
    # decomposition fallback
    fallback_equity_fraction: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


CONFIG = Config()
