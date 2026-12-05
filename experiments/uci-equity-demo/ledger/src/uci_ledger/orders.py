"""Signal order files (schema ``uci-demo-orders/v1``) and clock audits.

An order file is a precommitted list of one decision per fill week:

    {
      "schema": "uci-demo-orders/v1",
      "strategy": "NAME",
      "symbols": ["AAA", "BBB", ...],          # must equal the panel's sorted symbols
      "decisions": [
        {"decision_date": "YYYY-MM-DD",          # date of week t-1 (decision at its close)
         "fill_date":     "YYYY-MM-DD",          # date of week t (fill at its open)
         "action": "TARGET" | "HOLD",
         "weights": {"AAA": 0.25, ...}}          # TARGET only; omitted symbols = 0;
      ]                                          #   w >= 0, sum <= 1, remainder cash
    }

No other keys are allowed. The ledger checks structure, dates and weights; it CANNOT
prove that a file was written without seeing outcomes. Clock-correctness of an order
file is established either by its precommitment hash/timestamp (outside the ledger)
or by ``replay_audit``: re-running the frozen callable through the clock-correct
engine and requiring identical decisions.  ``perturbation_audit`` checks a callable
directly: replacing all rows from week t on must not change any decision for fill
weeks <= t.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .data import Panel
from .engine import HOLD, PolicyContext, PolicyError, RunResult, normalize_decision, run_policy

SCHEMA = "uci-demo-orders/v1"
_TOP_KEYS = {"schema", "strategy", "symbols", "decisions"}
_DEC_KEYS = {"decision_date", "fill_date", "action", "weights"}


class OrderFileError(ValueError):
    pass


def orders_from_run(res: RunResult) -> dict[str, Any]:
    decs = []
    for d in res.decisions:
        item = dict(decision_date=d.decision_date.isoformat(), fill_date=d.fill_date.isoformat(),
                    action=d.action)
        if d.action == "TARGET":
            item["weights"] = {s: float(w) for s, w in zip(res.symbols, d.weights) if w != 0.0}
        decs.append(item)
    return dict(schema=SCHEMA, strategy=res.name, symbols=list(res.symbols), decisions=decs)


def dump_orders(doc: dict[str, Any], path: str | Path) -> str:
    text = json.dumps(doc, indent=1, sort_keys=True, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256((text + "\n").encode("utf-8")).hexdigest()


def load_orders(path: str | Path) -> dict[str, Any]:
    def _no_const(c):
        raise OrderFileError(f"non-finite number {c} in order file")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_no_const)


def validate_orders(doc: dict[str, Any], panel: Panel, first_fill: int,
                    last_fill: int | None = None) -> list[np.ndarray | None]:
    """Return the validated decision list (weights or None) aligned to fill weeks."""
    if last_fill is None:
        last_fill = panel.n_weeks - 1
    if first_fill < 1:
        raise OrderFileError("order files need a prior close: first_fill >= 1")
    if not isinstance(doc, dict) or set(doc) != _TOP_KEYS:
        raise OrderFileError(f"top-level keys must be exactly {sorted(_TOP_KEYS)}")
    if doc["schema"] != SCHEMA:
        raise OrderFileError(f"schema {doc['schema']!r} != {SCHEMA!r}")
    if not isinstance(doc["strategy"], str) or not doc["strategy"]:
        raise OrderFileError("strategy must be a non-empty string")
    if tuple(doc["symbols"]) != panel.symbols:
        raise OrderFileError("order-file symbols differ from the opportunity set")
    decs = doc["decisions"]
    weeks = list(range(first_fill, last_fill + 1))
    if not isinstance(decs, list) or len(decs) != len(weeks):
        raise OrderFileError(f"need exactly {len(weeks)} decisions, got "
                             f"{len(decs) if isinstance(decs, list) else type(decs)}")
    out: list[np.ndarray | None] = []
    for j, (item, t) in enumerate(zip(decs, weeks)):
        where = f"decision {j}"
        if not isinstance(item, dict) or not set(item) <= _DEC_KEYS or \
                not {"decision_date", "fill_date", "action"} <= set(item):
            raise OrderFileError(f"{where}: bad keys {sorted(item) if isinstance(item, dict) else item}")
        try:
            dd = dt.date.fromisoformat(item["decision_date"])
            fd = dt.date.fromisoformat(item["fill_date"])
        except (TypeError, ValueError) as e:
            raise OrderFileError(f"{where}: bad date ({e})") from None
        if dd != panel.dates[t - 1] or fd != panel.dates[t]:
            raise OrderFileError(f"{where}: dates {dd}/{fd} != expected "
                                 f"{panel.dates[t - 1]}/{panel.dates[t]}")
        action = item["action"]
        if action == HOLD:
            if "weights" in item:
                raise OrderFileError(f"{where}: HOLD must not carry weights")
            out.append(None)
        elif action == "TARGET":
            w = item.get("weights")
            if not isinstance(w, dict):
                raise OrderFileError(f"{where}: TARGET needs a weights object")
            for s, x in w.items():
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise OrderFileError(f"{where}: weight for {s!r} is not a finite number")
            try:
                out.append(normalize_decision(w, panel.symbols))
            except PolicyError as e:
                raise OrderFileError(f"{where}: {e}") from None
        else:
            raise OrderFileError(f"{where}: action {action!r} not TARGET/HOLD")
    return out


def order_file_policy(doc: dict[str, Any], panel: Panel, first_fill: int,
                      last_fill: int | None = None) -> Callable[[PolicyContext], Any]:
    validated = validate_orders(doc, panel, first_fill, last_fill)

    def policy(ctx: PolicyContext) -> Any:
        if ctx.decision_date != panel.dates[first_fill + ctx.decision_number - 1]:
            raise OrderFileError("order replay out of step with the engine clock")
        w = validated[ctx.decision_number]
        return HOLD if w is None else w

    return policy


def decisions_equal(a: RunResult | list, b: RunResult | list, tol: float = 1e-12) -> list[str]:
    da = a.decisions if isinstance(a, RunResult) else a
    db = b.decisions if isinstance(b, RunResult) else b
    problems = []
    if len(da) != len(db):
        return [f"length {len(da)} != {len(db)}"]
    for j, (x, y) in enumerate(zip(da, db)):
        if (x.decision_date, x.fill_date, x.action) != (y.decision_date, y.fill_date, y.action):
            problems.append(f"decision {j}: {x.action}@{x.fill_date} vs {y.action}@{y.fill_date}")
        elif x.action == "TARGET" and float(np.max(np.abs(x.weights - y.weights))) > tol:
            problems.append(f"decision {j}: weights differ by "
                            f"{float(np.max(np.abs(x.weights - y.weights))):.3e}")
    return problems


def replay_audit(doc: dict[str, Any], panel: Panel, policy_factory: Callable[[], Any], *,
                 first_fill: int, last_fill: int | None = None, initial_cash: float,
                 fee_rate: float) -> list[str]:
    """Re-run the frozen callable clock-correctly; return mismatches vs the order file."""
    kw = dict(first_fill=first_fill, last_fill=last_fill, initial_cash=initial_cash,
              fee_rate=fee_rate, label="audit")
    live = run_policy(panel, policy_factory(), name="live", **kw)
    filed = run_policy(panel, order_file_policy(doc, panel, first_fill, last_fill),
                       name="file", **kw)
    return decisions_equal(live, filed)


def perturb_from(panel: Panel, t: int, seed: int) -> Panel:
    """Copy of ``panel`` whose open/close rows t.. are replaced by unrelated positive values."""
    rng = np.random.default_rng(seed)
    opens = np.array(panel.opens, copy=True)
    closes = np.array(panel.closes, copy=True)
    shape = opens[t:].shape
    opens[t:] = opens[t:] * np.exp(rng.normal(0.0, 0.3, shape))
    closes[t:] = closes[t:] * np.exp(rng.normal(0.0, 0.3, shape))
    return Panel(panel.symbols, panel.dates, panel.quarters, opens, closes,
                 source=f"perturbed[{t}:]", source_sha256="")


def perturbation_audit(panel: Panel, policy_factory: Callable[[], Any], *, first_fill: int,
                       last_fill: int | None = None, initial_cash: float, fee_rate: float,
                       cuts: list[int] | None = None, seed: int = 0) -> list[str]:
    """Decisions for fill weeks <= t must not change when rows >= t are replaced.

    Scope: detects leakage through the engine/context path (e.g. an off-by-one that
    exposes week t's row) and non-determinism. It does NOT detect a policy that reads
    prices out of band (captured objects, files, globals); input separation, code
    review or precommitted order files must exclude that.
    """
    if last_fill is None:
        last_fill = panel.n_weeks - 1
    kw = dict(first_fill=first_fill, last_fill=last_fill, initial_cash=initial_cash,
              fee_rate=fee_rate, label="audit")
    base = run_policy(panel, policy_factory(), name="base", **kw)
    problems = []
    for t in (cuts if cuts is not None else range(first_fill, last_fill + 1)):
        alt = run_policy(perturb_from(panel, t, seed + t), policy_factory(), name="alt", **kw)
        upto = t - first_fill + 1
        for p in decisions_equal(base.decisions[:upto], alt.decisions[:upto]):
            problems.append(f"cut {t}: {p}")
    return problems
