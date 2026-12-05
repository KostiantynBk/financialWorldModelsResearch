"""Action schema: keep fraction + long-only cash/stock target weights.

An action is ``(keep, w_cash, w_stocks[N])``:

* ``keep`` in [0, 1] is the fraction of every current position *and* of cash
  retained in kind at the fill open (never traded, never charged a fee).
  ``keep == 1`` is a hard HOLD: zero trades after any overnight gap.
* ``w = (w_cash, w_stocks)`` is a long-only target over the closed simplex
  (exact zeros and exact 100 % allowed) for the reallocated sleeve.

Rejected (``ActionError``), never repaired: non-finite numbers, keep outside
[0, 1], any negative weight, wrong length, unknown stock names, or a weight sum
off by more than ``SUM_TOL``. Sums within tolerance are renormalised exactly in
Decimal and the residual is recorded in the trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Sequence

from .numeric import CTX, ONE, ZERO, to_decimal

SUM_TOL = Decimal("1e-6")


class ActionError(ValueError):
    """Raised for unsupported or malformed actions."""


@dataclass(frozen=True)
class Action:
    keep: Decimal
    w_cash: Decimal
    w_stocks: tuple[Decimal, ...]
    sum_residual: Decimal = ZERO  # raw sum - 1, before exact renormalisation

    @property
    def is_hard_hold(self) -> bool:
        return self.keep == ONE

    def to_json(self) -> dict:
        return {"keep": str(self.keep), "w_cash": str(self.w_cash),
                "w_stocks": [str(w) for w in self.w_stocks],
                "raw_sum_minus_1": str(self.sum_residual)}


HOLD = "HOLD"


def _num(x: Any, what: str) -> Decimal:
    try:
        return to_decimal(x)
    except (TypeError, ValueError) as exc:
        raise ActionError(f"{what}: {exc}") from exc


def parse_action(raw: Any, stocks: Sequence[str]) -> Action:
    """Validate ``raw`` against the panel's stock order.

    Accepted forms: ``Action``; the string ``"HOLD"``; a 3-tuple
    ``(keep, w_cash, w_stocks)`` with ``w_stocks`` a length-N sequence in panel
    order; or a mapping ``{"keep", "w_cash", "w_stocks"}`` where ``w_stocks`` is
    a length-N sequence or a ``{name: weight}`` mapping (absent names = 0).
    """
    n = len(stocks)
    if isinstance(raw, str):
        if raw == HOLD:
            return Action(keep=ONE, w_cash=ONE, w_stocks=tuple(ZERO for _ in range(n)))
        raise ActionError(f"unsupported action string {raw!r}")
    if isinstance(raw, Action):
        keep, w_cash, ws = raw.keep, raw.w_cash, raw.w_stocks
    elif isinstance(raw, Mapping):
        if set(raw) != {"keep", "w_cash", "w_stocks"}:
            raise ActionError(f"action mapping needs exactly keep/w_cash/w_stocks; got {sorted(raw)}")
        keep, w_cash, ws = raw["keep"], raw["w_cash"], raw["w_stocks"]
    elif isinstance(raw, (tuple, list)) and len(raw) == 3:
        keep, w_cash, ws = raw
    else:
        raise ActionError(f"unsupported action type {type(raw).__name__}")

    if isinstance(ws, Mapping):
        unknown = set(ws) - set(stocks)
        if unknown:
            raise ActionError(f"weights for unknown stocks {sorted(unknown)}")
        ws = [ws.get(s, 0) for s in stocks]
    if isinstance(ws, (str, bytes)):
        raise ActionError("w_stocks must be a sequence or mapping")
    try:
        ws = list(ws)
    except TypeError as exc:
        raise ActionError("w_stocks must be a sequence or mapping") from exc
    if len(ws) != n:
        raise ActionError(f"expected {n} stock weights, got {len(ws)}")

    keep_d = _num(keep, "keep")
    if keep_d < 0 or keep_d > 1:
        raise ActionError(f"keep must be in [0, 1]; got {keep_d}")
    wc = _num(w_cash, "w_cash")
    wsd = [_num(w, f"w_stocks[{stocks[i]}]") for i, w in enumerate(ws)]
    for name, w in zip(("cash",) + tuple(stocks), [wc] + wsd):
        if w < 0:
            raise ActionError(f"negative weight for {name}: {w} (long-only; not clipped)")
    with CTX:
        total = wc + sum(wsd, ZERO)
        resid = total - ONE
        if abs(resid) > SUM_TOL:
            raise ActionError(f"weights sum to {total}, not 1 (tolerance {SUM_TOL})")
        if resid != 0:
            wc = wc / total
            wsd = [w / total for w in wsd]
    return Action(keep=keep_d, w_cash=wc, w_stocks=tuple(wsd), sum_residual=resid)
