"""Clock-correct weekly rollout of a policy through the ledger.

Timeline for every test week ``t`` (row index in the panel):

  close of week t-1  -> policy called with a PolicyContext holding ONLY weeks 0..t-1
                        (their opens and closes), its own cash/shares and run history.
  open of week t     -> mark ``open_pre`` (pre-fee value at O_t); if the decision is a
                        target, fill it at O_t with the per-side fee; mark ``open_post``.
                        HOLD never trades (open_post == open_pre).
  close of week t    -> mark ``close`` at C_t.

Marks: ``initial`` (initial cash at the close of week t0-1, decision time) followed by
``open_pre``, ``open_post``, ``close`` for every test week. Final value = last close
mark (no terminal sale). Drawdown uses all marks above; no intraweek highs/lows.
Price-only: no dividends, no interest on cash, no other cash flows.

Python is not a sandbox: the context holds copies of past rows only, made read-only,
but a deliberately malicious policy could still read files or globals.  Order files
(see orders.py) and the perturbation audit cover that gap.
"""
from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .data import Panel
from .ledger import Account, LedgerError, max_drawdown, validate_weights

HOLD = "HOLD"


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class PolicyContext:
    decision_date: dt.date | None   # date of week t-1 (its close has just printed); None pre-history
    decision_number: int            # 0 for the first decision in this run
    symbols: tuple[str, ...]
    dates: tuple[dt.date, ...]      # weeks 0..t-1 only
    quarters: tuple[str, ...]
    opens: np.ndarray               # (t, N) read-only copy
    closes: np.ndarray              # (t, N) read-only copy
    cash: float                     # after any fill this week, i.e. as of close t-1
    shares: np.ndarray              # (N,) read-only copy
    last_close_value: float         # cash + shares * C_{t-1}
    initial_cash: float


@dataclass
class Decision:
    decision_date: dt.date | None
    fill_date: dt.date
    action: str                     # "TARGET" or "HOLD"
    weights: np.ndarray | None      # validated (N,) or None for HOLD


@dataclass
class RunResult:
    name: str
    label: str                      # e.g. "primary_Q2" or "secondary_fullfile_nonlearned"
    symbols: tuple[str, ...]
    initial_cash: float
    fee_rate: float
    decisions: list[Decision] = field(default_factory=list)
    marks: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)       # one row per stock per fill week
    holdings: list[dict[str, Any]] = field(default_factory=list)    # one row per close
    summary: dict[str, Any] = field(default_factory=dict)


def normalize_decision(raw: Any, symbols: Sequence[str]) -> np.ndarray | None:
    """Return validated weights, or None for HOLD. Missing mapping keys mean 0."""
    n = len(symbols)
    if isinstance(raw, str):
        if raw == HOLD:
            return None
        raise PolicyError(f"unknown string decision {raw!r}; only {HOLD!r} allowed")
    if raw is None:
        raise PolicyError("None is not a decision; return 'HOLD' explicitly")
    if isinstance(raw, Mapping):
        unknown = set(raw) - set(symbols)
        if unknown:
            raise PolicyError(f"weights for symbols outside the opportunity set: {sorted(unknown)}")
        vec = np.array([float(raw.get(s, 0.0)) for s in symbols], dtype=float)
    else:
        vec = np.asarray(raw, dtype=float)
        if vec.shape != (n,):
            raise PolicyError(f"weight vector shape {vec.shape} != ({n},)")
    try:
        return validate_weights(vec, n)
    except LedgerError as e:
        raise PolicyError(str(e)) from e


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=float, copy=True)
    a.setflags(write=False)
    return a


def build_context(panel: Panel, t: int, account: Account, decision_number: int,
                  initial_cash: float, allow_pre_history: bool = False) -> PolicyContext:
    if t < 0 or (t == 0 and not allow_pre_history):
        raise PolicyError("a fill week needs at least one prior closed week")
    closes = _ro(panel.closes[:t])
    return PolicyContext(
        decision_date=panel.dates[t - 1] if t > 0 else None,
        decision_number=decision_number,
        symbols=panel.symbols,
        dates=panel.dates[:t],
        quarters=panel.quarters[:t],
        opens=_ro(panel.opens[:t]),
        closes=closes,
        cash=float(account.cash),
        shares=_ro(account.shares),
        last_close_value=account.value(closes[-1]) if t > 0 else float(account.cash),
        initial_cash=float(initial_cash),
    )


Policy = Callable[[PolicyContext], Any]


def run_policy(panel: Panel, policy: Policy, *, first_fill: int, last_fill: int | None = None,
               initial_cash: float, fee_rate: float, name: str, label: str,
               allow_pre_history_start: bool = False) -> RunResult:
    """Run ``policy`` over fill weeks first_fill..last_fill (inclusive) of ``panel``.

    ``allow_pre_history_start`` permits first_fill == 0 (decision before any price row,
    empty history); intended only for information-free full-file supplements.
    """
    if last_fill is None:
        last_fill = panel.n_weeks - 1
    lo = 0 if allow_pre_history_start else 1
    if not (lo <= first_fill <= last_fill < panel.n_weeks):
        raise PolicyError(f"bad fill range {first_fill}..{last_fill} for {panel.n_weeks} weeks")
    if not (0.0 <= fee_rate < 1.0):
        raise PolicyError("fee rate outside [0, 1)")
    syms = panel.symbols
    n = len(syms)
    acct = Account(n, initial_cash)
    res = RunResult(name, label, syms, float(initial_cash), float(fee_rate))
    res.marks.append(dict(week_index=first_fill - 1,
                          date=panel.dates[first_fill - 1].isoformat() if first_fill > 0 else "",
                          kind="initial", value=float(initial_cash), cash=float(initial_cash),
                          equity=0.0))
    for dn, t in enumerate(range(first_fill, last_fill + 1)):
        ctx = build_context(panel, t, acct, dn, initial_cash, allow_pre_history_start)
        w = normalize_decision(policy(ctx), syms)
        dec = Decision(panel.dates[t - 1] if t > 0 else None, panel.dates[t],
                       HOLD if w is None else "TARGET", w)
        res.decisions.append(dec)

        o = np.asarray(panel.opens[t], dtype=float)
        c = np.asarray(panel.closes[t], dtype=float)
        date = panel.dates[t].isoformat()
        pre_eq = acct.equity_notional(o)
        pre = acct.cash + float(pre_eq.sum())
        res.marks.append(dict(week_index=t, date=date, kind="open_pre", value=pre,
                              cash=acct.cash, equity=float(pre_eq.sum())))
        if w is not None:
            f = acct.fill_target(w, o, fee_rate)
            for i, s in enumerate(syms):
                res.fills.append(dict(
                    week_index=t, fill_date=date,
                    decision_date=dec.decision_date.isoformat() if dec.decision_date else "",
                    symbol=s, open_price=float(o[i]), target_weight=float(w[i]),
                    shares_before=float(f.shares_before[i]), shares_after=float(f.shares_after[i]),
                    notional_before=float(f.old_notional[i]), notional_after=float(f.new_notional[i]),
                    traded_notional=float(f.traded_notional[i]),
                    fee=fee_rate * abs(float(f.traded_notional[i])),
                    filled_weight_of_post_fee_value=float(f.new_notional[i] / f.post_value),
                    filled_weight_of_pre_fee_value=float(f.new_notional[i] / f.pre_value),
                ))
        post_eq = acct.equity_notional(o)
        res.marks.append(dict(week_index=t, date=date, kind="open_post",
                              value=acct.cash + float(post_eq.sum()), cash=acct.cash,
                              equity=float(post_eq.sum())))
        close_eq = acct.equity_notional(c)
        close_val = acct.cash + float(close_eq.sum())
        res.marks.append(dict(week_index=t, date=date, kind="close", value=close_val,
                              cash=acct.cash, equity=float(close_eq.sum())))
        row = dict(week_index=t, date=date, cash=acct.cash, value=close_val)
        for i, s in enumerate(syms):
            row[f"shares_{s}"] = float(acct.shares[i])
        for i, s in enumerate(syms):
            row[f"weight_{s}"] = float(close_eq[i] / close_val) if close_val > 0 else 0.0
        res.holdings.append(row)
    res.summary = summarize(res)
    return res


def summarize(res: RunResult) -> dict[str, Any]:
    values = [m["value"] for m in res.marks]
    closes = [m for m in res.marks if m["kind"] == "close"]
    final = closes[-1]["value"]
    close_vals = [res.initial_cash] + [m["value"] for m in closes]
    weekly_log = [math.log(b / a) for a, b in zip(close_vals, close_vals[1:])]
    fees = sum(f["fee"] for f in res.fills)
    buys = sum(f["traded_notional"] for f in res.fills if f["traded_notional"] > 0)
    sells = -sum(f["traded_notional"] for f in res.fills if f["traded_notional"] < 0)
    exposures = [m["equity"] / m["value"] for m in closes]
    postfill = [m for m in res.marks if m["kind"] == "open_post"]
    weight_cols = [k for k in res.holdings[0] if k.startswith("weight_")]
    max_w = max(max(h[k] for k in weight_cols) for h in res.holdings) if weight_cols else 0.0
    n_target = sum(d.action == "TARGET" for d in res.decisions)
    n_trading = len({f["week_index"] for f in res.fills if f["traded_notional"] != 0.0})
    peak_dd = max_drawdown(values)
    return dict(
        name=res.name, label=res.label,
        first_fill_date=res.decisions[0].fill_date.isoformat(),
        last_mark_date=closes[-1]["date"], n_weeks=len(res.decisions),
        initial_cash=res.initial_cash, fee_rate=res.fee_rate,
        final_value=final, net_profit=final - res.initial_cash,
        total_return=final / res.initial_cash - 1.0,
        log_return=math.log(final / res.initial_cash),
        max_drawdown=peak_dd,
        min_mark=min(values),
        total_fees=fees, buy_notional=buys, sell_notional=sells,
        turnover_over_initial=(buys + sells) / res.initial_cash,
        n_target_decisions=n_target, n_hold_decisions=len(res.decisions) - n_target,
        n_weeks_with_trades=n_trading,
        mean_close_equity_exposure=float(np.mean(exposures)),
        mean_postfill_equity_exposure=float(np.mean([m["equity"] / m["value"] for m in postfill])),
        mean_postfill_equity_dollars=float(np.mean([m["equity"] for m in postfill])),
        max_close_single_weight=max_w,
        weekly_close_log_returns=weekly_log,
        n_marks=len(values),
    )
