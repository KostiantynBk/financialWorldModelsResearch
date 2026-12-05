"""Shared Decimal context and strict number parsing (no silent repair)."""

from __future__ import annotations

import math
from decimal import Context, Decimal, DivisionByZero, InvalidOperation, Overflow, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Any

PREC = 60
_BASE = Context(prec=PREC, rounding=ROUND_HALF_EVEN,
                traps=[InvalidOperation, DivisionByZero, Overflow])


class _Ctx:
    """``with CTX:`` activates the evaluator's 60-digit Decimal context (nestable)."""

    def __enter__(self):
        cm = localcontext(_BASE)
        self._stack = getattr(self, "_stack", [])
        self._stack.append(cm)
        return cm.__enter__()

    def __exit__(self, *exc):
        return self._stack.pop().__exit__(*exc)


CTX = _Ctx()
ZERO = Decimal(0)
ONE = Decimal(1)


def to_decimal(value: Any) -> Decimal:
    """Convert int/str/Decimal/Fraction/float (incl. numpy scalars) to Decimal.

    Floats use their shortest round-trip repr. Booleans, None, NaN and infinities
    raise ``ValueError``.
    """
    if value is None or isinstance(value, bool):
        raise ValueError(f"not a number: {value!r}")
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, int):
        d = Decimal(value)
    elif isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"not a number: {value!r}") from exc
    elif isinstance(value, Fraction):
        with CTX:
            d = Decimal(value.numerator) / Decimal(value.denominator)
    else:
        if type(value).__name__.startswith("bool"):
            raise ValueError(f"not a number: {value!r}")
        try:
            f = float(value)  # numpy scalars, float32 etc.
        except (TypeError, ValueError) as exc:
            raise ValueError(f"not a number: {value!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"non-finite number: {value!r}")
        d = Decimal(repr(f))
    if not d.is_finite():
        raise ValueError(f"non-finite number: {value!r}")
    return d
