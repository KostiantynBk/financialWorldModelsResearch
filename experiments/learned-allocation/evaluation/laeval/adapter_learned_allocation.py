"""Small frozen adapter for the sibling ``learned_allocation`` implementation (synthetic only).

* ``FrozenCheckpointPolicy`` loads ``actor_R.pt`` / ``actor_I.pt`` through the
  implementer's ``FrozenPolicy`` and maps the evaluator's ``DecisionContext`` to
  its documented dict (opens/closes of sessions 0..k-1, own cash and shares at
  close k-1). It returns ``(keep, w_cash, w_stocks)`` in the agreed "sleeve"
  convention; the evaluator validates it and fills it on its own ledger.
* ``evaluate_run_dir`` re-generates the invented market from ``report.json``'s
  ``market_spec`` with the implementer's generator, checks the recorded
  ``synthetic_X_sha256``, and evaluates CASH, EW_BUY_HOLD, R and I over the
  recorded evaluation window. It never trains, refits or generates branches.

Torch and the implementer's package are imported lazily, only here.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from decimal import Decimal

from .baselines import CashBook, EqualWeightBuyAndHold
from .numeric import to_decimal
from .panel import SCOPE, PanelError, SyntheticPanel
from .runner import DecisionContext, run_books

DEFAULT_SRC = Path(__file__).resolve().parents[2] / "src"
ARMS = ("R", "I")


class FeeConfigError(ValueError):
    """Missing, conflicting, non-finite or unsupported locked fee rate (raised before scoring)."""


def _parse_rate(raw: Any, where: str) -> Decimal:
    if raw is None or isinstance(raw, bool):
        raise FeeConfigError(f"fee_rate missing/invalid at {where}: {raw!r}")
    try:
        d = to_decimal(raw)
    except (TypeError, ValueError) as exc:
        raise FeeConfigError(f"fee_rate non-finite/invalid at {where}: {raw!r}") from exc
    if not (Decimal(0) <= d < Decimal(1)):
        raise FeeConfigError(f"fee_rate {d} at {where} outside supported [0, 1)")
    return d


def _checkpoint_fee(path: Path):
    """Locked fee_rate in a checkpoint's meta.config (None if the meta has no config)."""
    import torch
    payload = torch.load(path, weights_only=True)
    cfg = (payload.get("meta") or {}).get("config")
    if cfg is None:
        return None
    if "fee_rate" not in cfg:
        raise FeeConfigError(f"{path.name}: meta.config has no fee_rate")
    return cfg["fee_rate"]


def resolve_fee_rate(rep: dict, run_dir: Path | None = None) -> Decimal:
    """One locked per-side fee rate shared by R and I, or FeeConfigError.

    Reads ``arms.{R,I}.config.fee_rate`` (required), any top-level ``fee_rate``
    and, if ``run_dir`` is given, each checkpoint's ``meta.config.fee_rate``.
    All values present must be valid and identical; nothing is defaulted.
    """
    arms = rep.get("arms")
    if not isinstance(arms, dict):
        raise FeeConfigError("report has no arms section; cannot read locked fee_rate")
    found: dict[str, Decimal] = {}
    for arm in ARMS:
        cfg = (arms.get(arm) or {}).get("config")
        if not isinstance(cfg, dict) or "fee_rate" not in cfg:
            raise FeeConfigError(f"arms.{arm}.config.fee_rate missing")
        found[f"arms.{arm}.config"] = _parse_rate(cfg["fee_rate"], f"arms.{arm}.config")
    if "fee_rate" in rep:
        found["report.fee_rate"] = _parse_rate(rep["fee_rate"], "report.fee_rate")
    if len(set(found.values())) != 1:  # report-level conflict: reject before opening any file
        raise FeeConfigError(f"conflicting locked fee_rate values: { {k: str(v) for k, v in found.items()} }")
    if run_dir is not None:
        for arm in ARMS:
            ck = Path(run_dir) / f"actor_{arm}.pt"
            raw = _checkpoint_fee(ck)
            if raw is not None:
                found[f"{ck.name}.meta.config"] = _parse_rate(raw, f"{ck.name}.meta.config")
    if len(set(found.values())) != 1:
        raise FeeConfigError(f"conflicting locked fee_rate values: { {k: str(v) for k, v in found.items()} }")
    return next(iter(found.values()))


def _impl(src_dir: str | Path | None = None):
    src = str(Path(src_dir) if src_dir else DEFAULT_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    return importlib.import_module("learned_allocation")


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel_from_arrays(open_: Any, close: Any, *, provenance: str) -> SyntheticPanel:
    """Invented (T, N) open/close float arrays -> validated panel (exact float reprs)."""
    o = np.asarray(open_, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    if o.ndim != 2 or o.shape != c.shape:
        raise PanelError("open/close must be equal-shape 2-D arrays")
    if not (np.isfinite(o).all() and np.isfinite(c).all()):
        raise PanelError("non-finite quote in invented arrays (not imputed)")
    stocks = [f"SYN{i:02d}" for i in range(o.shape[1])]
    return SyntheticPanel(scope=SCOPE, provenance=provenance, stocks=stocks,
                          opens=[[repr(float(x)) for x in row] for row in o],
                          closes=[[repr(float(x)) for x in row] for row in c], events=[])


class FrozenCheckpointPolicy:
    """Deterministic wrapper around the implementer's FrozenPolicy (no learning)."""

    def __init__(self, checkpoint: str | Path, src_dir: str | Path | None = None):
        _impl(src_dir)
        adapter = importlib.import_module("learned_allocation.adapter")
        self.checkpoint = str(checkpoint)
        self.file_sha256 = _sha256_file(checkpoint)
        self._frozen = adapter.FrozenPolicy.from_checkpoint(checkpoint)
        self.lookback = int(self._frozen.lookback)
        self.param_sha256 = self._frozen.param_sha256

    def __call__(self, ctx: DecisionContext):
        if ctx.decision_index < self.lookback + 1:
            raise ValueError(f"decision {ctx.decision_index} has fewer than lookback+1 sessions")
        keep, w_cash, w = self._frozen({"opens": ctx.opens, "closes": ctx.closes,
                                        "cash": ctx.cash, "shares": ctx.shares})
        return (float(keep), float(w_cash), [float(x) for x in np.asarray(w, dtype=np.float64)])

    def describe(self) -> dict:
        return {"checkpoint": Path(self.checkpoint).name, "file_sha256": self.file_sha256,
                "param_sha256": self.param_sha256, "lookback": self.lookback}


def evaluate_run_dir(run_dir: str | Path, src_dir: str | Path | None = None) -> dict:
    run_dir = Path(run_dir)
    rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    if rep.get("synthetic_only") is not True:
        raise PanelError("run report is not marked synthetic_only; refusing")
    fee = resolve_fee_rate(rep, run_dir)  # before any regeneration or scoring
    impl = _impl(src_dir)
    syn = importlib.import_module("learned_allocation.synthetic")
    spec = syn.MarketSpec(**rep["market_spec"])
    mkt = syn.generate_market(spec)
    x_sha = hashlib.sha256(np.ascontiguousarray(mkt.X).tobytes()).hexdigest()
    if x_sha != rep["synthetic_X_sha256"]:
        raise PanelError("regenerated invented market does not match the recorded synthetic_X_sha256")
    panel = panel_from_arrays(mkt.open, mkt.close,
                              provenance=f"learned_allocation.synthetic.generate_market({spec.to_dict()})")
    start, end = rep["split"]["eval_decisions"]
    books = [("CASH", CashBook()), ("EW_BUY_HOLD", EqualWeightBuyAndHold())]
    arms = {}
    for arm in ("R", "I"):
        pol = FrozenCheckpointPolicy(run_dir / f"actor_{arm}.pt", src_dir)
        recorded = rep.get("arms", {}).get(arm, {}).get("checkpoint_param_sha256")
        if recorded is not None and recorded != pol.param_sha256:
            raise RuntimeError(f"checkpoint {arm} parameters differ from the run report")
        arms[arm] = pol.describe()
        books.append((arm, pol))
    out = run_books(panel, books, first_decision=start, last_decision=end - 1, fee_rate=fee)
    impl_eval = rep.get("evaluation", {})
    pairs = {"CASH": "cash", "EW_BUY_HOLD": "ew_buy_and_hold", "R": "R", "I": "I"}
    xcheck = {}
    for b in out["books"]:
        theirs = impl_eval.get(pairs[b["name"]], {}).get("ending_value")
        if theirs is not None:
            mine = float(b["summary"]["ending_usd"])
            xcheck[b["name"]] = {"evaluator_ending_usd": mine, "implementer_ending_usd": theirs,
                                 "abs_diff_usd": abs(mine - float(theirs))}
    out["learned_allocation"] = {"run_report_sha256": _sha256_file(run_dir / "report.json"),
                                 "locked_fee_rate_each_side": str(fee),
                                 "synthetic_X_sha256": x_sha, "scenario": rep.get("scenario"),
                                 "arms": arms, "implementer_version": getattr(impl, "__version__", None),
                                 "ending_value_crosscheck": xcheck}
    return out
