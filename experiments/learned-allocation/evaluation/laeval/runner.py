"""Deterministic book runner: causal context -> frozen policy -> fill at open -> mark at close.

For decision ``k = 1..T`` the policy receives a ``DecisionContext`` built from
completed sessions ``0..k-1`` only (fresh read-only float64 copies) plus its OWN
book at close ``k-1``. The action is validated, filled at open ``k`` by the
Decimal ledger (cross-checked by the float64 ledger) and the book is marked at
close ``k``. Prices come only from the panel; actions never change them. There
is no terminal liquidation: the ending value is the last close mark.

Books are run one after another with independent ledgers; no book sees any
other book's state, and results are reported in input order without ranking.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import ledger_decimal as LD
from . import ledger_float as LF
from .actions import Action, parse_action
from .numeric import CTX, ONE, ZERO, to_decimal
from .panel import SCOPE, SyntheticPanel

INITIAL_CASH = Decimal("10000")
FEE_RATE = Decimal("0.001")  # 10 bp of actual stock notional traded, each side
CONVENTION = "sleeve-v1"
BANNER = ("SYNTHETIC INVENTED DATA ONLY. Not a market result; the evaluator rejects "
          "missing quotes and corporate events and makes no claim of market readiness.")

Policy = Callable[["DecisionContext"], Any]


def _ro(a) -> np.ndarray:
    arr = np.array(a, dtype=np.float64, copy=True)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class DecisionContext:
    """Everything a policy may see at decision ``k`` (after close ``k-1``)."""

    decision_index: int                  # k; fills at open k
    first_decision: int                  # first decision of this evaluation (same for all books)
    stocks: tuple[str, ...]              # panel order
    labels: tuple[str, ...] | None       # labels of sessions 0..k-1
    opens: np.ndarray                    # shape (k, N): sessions 0..k-1
    closes: np.ndarray                   # shape (k, N): sessions 0..k-1
    shares: np.ndarray                   # own shares held, shape (N,)
    cash: float                          # own cash at close k-1
    value_prev_close: float              # own book value at close k-1
    weights_prev_close: np.ndarray       # (N+1,): [cash, stock_1..stock_N] at close k-1
    initial_cash: float
    fee_rate: float

    @property
    def n_stocks(self) -> int:
        return len(self.stocks)


def _build_context(panel: SyntheticPanel, k: int, first: int, shares, cash, fee_rate,
                   initial) -> DecisionContext:
    closes_prev = panel.close_dec(k - 1)
    value, stock_val = LD.mark(shares, cash, closes_prev)
    with CTX:
        if value > 0:
            w = [cash / value] + [s * p / value for s, p in zip(shares, closes_prev)]
        else:
            w = [ONE] + [ZERO] * len(shares)
    labels = None if panel.labels is None else tuple(panel.labels[:k])
    return DecisionContext(
        decision_index=k, first_decision=first, stocks=panel.stocks, labels=labels,
        opens=_ro([panel.open_f(t) for t in range(k)]),
        closes=_ro([panel.close_f(t) for t in range(k)]),
        shares=_ro([float(s) for s in shares]), cash=float(cash),
        value_prev_close=float(value), weights_prev_close=_ro([float(x) for x in w]),
        initial_cash=float(initial), fee_rate=float(fee_rate))


def _s(d: Decimal) -> str:
    """Full-precision string without trailing zeros; tiny residuals in E notation."""
    if d == 0:
        return "0"
    if abs(d) < Decimal("1e-12"):
        return format(d, "E")
    with CTX:
        return format(d.normalize(), "f")


def run_book(panel: SyntheticPanel, policy: Policy, name: str = "book", *,
             initial_cash: Any = INITIAL_CASH, fee_rate: Any = FEE_RATE,
             first_decision: int = 1, last_decision: int | None = None) -> dict:
    """Evaluate one book. Cash ``initial_cash`` at close ``first_decision-1``; decisions
    ``first_decision..last_decision`` (default: all). Earlier sessions are visible
    history (warm-up) only."""
    if not isinstance(panel, SyntheticPanel) or panel.scope != SCOPE:
        raise TypeError("run_book only accepts a validated synthetic-only SyntheticPanel")
    last = panel.n_decisions if last_decision is None else last_decision
    if not (isinstance(first_decision, int) and isinstance(last, int)
            and 1 <= first_decision <= last <= panel.n_decisions):
        raise ValueError(f"need 1 <= first_decision <= last_decision <= {panel.n_decisions}")
    initial = to_decimal(initial_cash)
    c = to_decimal(fee_rate)
    if initial <= 0 or not (ZERO <= c < ONE):
        raise ValueError("initial cash must be > 0 and 0 <= fee_rate < 1")
    if hasattr(policy, "reset"):
        policy.reset()
    n = panel.n_stocks
    shares = [ZERO] * n
    cash = initial
    fshares, fcash = [0.0] * n, float(initial)
    cf = float(c)

    marks = [("close", first_decision - 1, initial)]
    trace = []
    tot_fee = tot_buy = tot_sell = turnover_sum = ZERO
    max_xdiff = 0.0
    max_ident = ZERO
    expo_close, expo_post = [], []
    n_hold = n_trade = 0

    for k in range(first_decision, last + 1):
        ctx = _build_context(panel, k, first_decision, shares, cash, c, initial)
        value_prev = Decimal(0) + LD.mark(shares, cash, panel.close_dec(k - 1))[0]
        raw = policy(ctx)
        action: Action = parse_action(raw, panel.stocks)
        opens = panel.open_dec(k)
        f = LD.fill(shares, cash, opens, action, c)
        shares, cash = list(f.shares_after), f.cash_after
        close_val, close_stock = LD.mark(shares, cash, panel.close_dec(k))
        _, post_stock = LD.mark(shares, ZERO, opens)

        # independent float64 ledger
        fsh, fca, fpre, fpost, ffee = LF.fill(
            fshares, fcash, panel.open_f(k), float(action.keep), float(action.w_cash),
            [float(x) for x in action.w_stocks], cf)
        fshares, fcash = fsh, fca
        fclose = LF.mark(fshares, fcash, panel.close_f(k))
        max_xdiff = max(max_xdiff, abs(fpre - float(f.value_pre)), abs(fpost - float(f.value_post)),
                        abs(fclose - float(close_val)), abs(ffee - float(f.fee)))
        max_ident = max(max_ident, abs(f.identity_residual))

        with CTX:
            tot_fee += f.fee
            tot_buy += f.buy_notional
            tot_sell += f.sell_notional
            to = f.traded_notional / f.value_pre if f.value_pre > 0 else ZERO
            turnover_sum += to
            e_post = post_stock / f.value_post if f.value_post > 0 else ZERO
            e_close = close_stock / close_val if close_val > 0 else ZERO
        expo_post.append(e_post)
        expo_close.append(e_close)
        if f.orders:
            n_trade += 1
        if action.is_hard_hold:
            n_hold += 1
        marks += [("open_pre_fee", k, f.value_pre), ("open_post_fee", k, f.value_post),
                  ("close", k, close_val)]
        trace.append({
            "decision": k, "context_sessions": f"0..{k - 1}", "fill_session": k,
            "fill_label": panel.label(k), "decision_label": panel.label(k - 1),
            "action": action.to_json(), "hard_hold": action.is_hard_hold,
            "value_prev_close": _s(value_prev), "open_pre_fee": _s(f.value_pre),
            "fee": _s(f.fee), "open_post_fee": _s(f.value_post), "close": _s(close_val),
            "cash_after_fill": _s(cash), "reallocated_pool": _s(f.pool_y),
            "traded_notional": _s(f.traded_notional), "turnover": _s(to),
            "exposure_post_fill": _s(e_post), "exposure_close": _s(e_close),
            "orders": [{"stock": panel.stocks[o.index],
                        "side": "BUY" if o.delta_shares > 0 else "SELL",
                        "shares_before": _s(o.shares_before), "shares_after": _s(o.shares_after),
                        "delta_shares": _s(o.delta_shares), "fill_price": _s(o.fill_price),
                        "notional": _s(o.notional), "fee": _s(o.fee)} for o in f.orders],
        })

    with CTX:
        ending = marks[-1][2]
        low = min(marks, key=lambda m: m[2])
        decline = max(ZERO, initial - low[2])
        peak, mdd = initial, ZERO
        for _, _, v in marks:
            peak = max(peak, v)
            mdd = max(mdd, (peak - v) / peak)
        nd = Decimal(len(trace))
        summary = {
            "initial_usd": _s(initial), "ending_usd": _s(ending),
            "net_pnl_usd": _s(ending - initial), "total_fees_usd": _s(tot_fee),
            "buy_notional_usd": _s(tot_buy), "sell_notional_usd": _s(tot_sell),
            "traded_notional_usd": _s(tot_buy + tot_sell),
            "turnover_sum_one_way": _s(turnover_sum),
            "max_decline_from_initial_usd": _s(decline),
            "max_decline_from_initial_pct": _s(100 * decline / initial),
            "lowest_mark": {"kind": low[0], "session": low[1], "usd": _s(low[2])},
            "max_drawdown_peak_to_trough_pct": _s(100 * mdd),
            "mean_exposure_close": _s(sum(expo_close, ZERO) / nd),
            "mean_exposure_post_fill": _s(sum(expo_post, ZERO) / nd),
            "min_exposure_close": _s(min(expo_close)), "max_exposure_close": _s(max(expo_close)),
            "first_decision": first_decision, "last_decision": last,
            "start_mark_session": first_decision - 1,
            "n_decisions": len(trace), "n_hard_hold": n_hold,
            "n_decisions_with_trades": n_trade,
            "fee_rate_each_side": _s(c), "terminal_liquidation": False,
            "final_shares": {s: _s(x) for s, x in zip(panel.stocks, shares)},
            "final_cash_usd": _s(cash),
            "float64_crosscheck_max_abs_diff_usd": max_xdiff,
            "cash_identity_max_residual_usd": _s(max_ident),
        }
    return {"name": name, "summary": summary, "trace": trace,
            "marks": [{"kind": m[0], "session": m[1], "usd": _s(m[2])} for m in marks]}


def run_books(panel: SyntheticPanel, policies: Mapping[str, Policy] | Sequence[tuple[str, Policy]], *,
              initial_cash: Any = INITIAL_CASH, fee_rate: Any = FEE_RATE,
              first_decision: int = 1, last_decision: int | None = None) -> dict:
    """Run each named policy on its own isolated book; report in input order (no ranking)."""
    items = list(policies.items()) if isinstance(policies, Mapping) else list(policies)
    names = [nm for nm, _ in items]
    if len(set(names)) != len(names):
        raise ValueError("book names must be unique")
    seen: dict[int, str] = {}
    for nm, pol in items:
        if not isinstance(pol, (types.FunctionType, types.BuiltinFunctionType)):
            if id(pol) in seen:
                raise ValueError(f"books {seen[id(pol)]!r} and {nm!r} share one stateful policy "
                                 "object; give each book its own instance")
            seen[id(pol)] = nm
    fp_before = panel.fingerprint()
    books = [run_book(panel, pol, nm, initial_cash=initial_cash, fee_rate=fee_rate,
                      first_decision=first_decision, last_decision=last_decision)
             for nm, pol in items]
    if panel.fingerprint() != fp_before:  # pragma: no cover - panel is immutable
        raise RuntimeError("panel changed during evaluation")
    return {
        "banner": BANNER, "scope": panel.scope, "provenance": panel.provenance,
        "panel_sha256": fp_before, "stocks": list(panel.stocks),
        "panel_sessions": panel.n_decisions + 1,
        "window": {"first_decision": first_decision,
                   "last_decision": panel.n_decisions if last_decision is None else last_decision,
                   "start": f"cash at close {first_decision - 1}; earlier sessions are history only"},
        "config": {"initial_cash_usd": str(to_decimal(initial_cash)),
                   "fee_rate_each_side": str(to_decimal(fee_rate)),
                   "cash_rate": "0", "long_only": True, "fractional_shares": True,
                   "fill_convention": CONVENTION,
                   "timeline": "decision k sees sessions 0..k-1; fills at open k; marks at close k",
                   "terminal_liquidation": False, "ranking": None},
        "books": books,
    }
