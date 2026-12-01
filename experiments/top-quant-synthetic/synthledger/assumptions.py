"""Study conventions and PLACEHOLDERS. Nothing in this module is an official Arena parameter.

Official settings are unknown before the index reveal (contract v2, Appendix D). They are deliberately not guessed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

from .errors import InputError

# Intentionally empty: no official parameter, score, account or data feed was accessed or assumed.
OFFICIAL_PARAMETERS = MappingProxyType({})

UNKNOWN_PRE_REVEAL = (
    "index and point-in-time constituent source; concentration caps",
    "execution window and valuation (fill) price",
    "cost model: fee rate k and any spread/impact model",
    "cash remuneration",
    "dividend and corporate-action treatment in the official ledger",
    "observation frequency and convention of the official period volatility",
    "permission and point-in-time availability of fundamentals and sectors",
    "concrete development/validation/evaluation split dates",
)


@dataclass(frozen=True)
class Assumptions:
    fee_rate: float = 0.0010  # PLACEHOLDER k = 10 bps of equity traded value (contract v2 App. D); no fee on cash
    half_spread: float = 0.0  # PLACEHOLDER, kept separate from k: buys fill at p(1+h), sells at p(1-h)
    cash_rate_per_session: float = 0.0  # PLACEHOLDER cash remuneration (contract default 0)
    weight_cap: float | None = None  # PLACEHOLDER: official caps unknown; ledger rejects targets above it
    fill_price: str = "close"  # PLACEHOLDER: fill at the close of t+1; the only supported mode
    dust: float = 1e-12  # trades smaller than dust * NAV are skipped (numerical guard, not a cost model)

    def __post_init__(self):
        for name, lo, hi in (("fee_rate", 0.0, 0.05), ("half_spread", 0.0, 0.05), ("dust", 0.0, 1e-6)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
                raise InputError(f"{name} must be in [{lo}, {hi}], got {v!r}")
        r = self.cash_rate_per_session
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= -1:
            raise InputError(f"cash_rate_per_session must be finite and > -1, got {r!r}")
        if self.weight_cap is not None and not (isinstance(self.weight_cap, (int, float))
                                                and 0 < self.weight_cap <= 1):
            raise InputError(f"weight_cap must be in (0, 1], got {self.weight_cap!r}")
        if self.fill_price != "close":
            raise InputError(f"fill_price {self.fill_price!r} unsupported (only 'close'); official price unknown")
