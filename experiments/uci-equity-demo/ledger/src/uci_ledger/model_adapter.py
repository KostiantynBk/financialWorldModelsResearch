"""Adapter for the model author's frozen inference API (``../models/active_models.py``):

    active_models.weights(capsule, arm, opens_so_far, closes_so_far, tickers) -> ndarray

``opens_so_far``/``closes_so_far`` are the materialized rows from the first training
week through the decision week inclusive (PolicyContext.opens/closes). The return is a
target-fraction vector (never HOLD); it is validated by the engine like any decision.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .engine import PolicyContext

ARMS = ("DIRECT", "REPLAY", "IMAGINE")


def code_hashes(models_dir: str | Path) -> dict[str, str]:
    d = Path(models_dir).resolve()
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.py"))}


def load_active_models(models_dir: str | Path):
    d = Path(models_dir).resolve()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))  # active_models imports its sibling uci_core
    spec = importlib.util.spec_from_file_location("active_models", d / "active_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_arm_policy(module: Any, capsule: Any, arm: str):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")

    def policy(ctx: PolicyContext) -> np.ndarray:
        w = module.weights(capsule, arm, ctx.opens, ctx.closes, list(ctx.symbols))
        return np.asarray(w, dtype=float)

    policy.__name__ = f"arm_{arm}"
    return policy
