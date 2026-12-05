"""Inference API for the frozen UCI 2011 demonstration models.

    weights(capsule, arm, opens_so_far, closes_so_far, tickers) -> np.ndarray

* capsule: dict from ``load_capsule(path)`` (or a path to capsule.json).
* arm: "DIRECT", "REPLAY" or "IMAGINE".
* opens_so_far, closes_so_far: float arrays (weeks, n_tickers) holding all
  published weekly opens/closes from the first Q1 week through decision week t
  inclusive (same row count; the decision is made at closes_so_far[-1]).
* tickers: ticker strings; must equal the capsule's alphabetical list.

Returns a 1D float64 array of nonnegative target weights (sum <= 1), as
fractions of post-cost NAV at the next week's open fill; cash is the residual.
Fewer than 5 weeks of history -> all cash. No future rows are needed or used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import uci_core as core

ARMS = ("DIRECT", "REPLAY", "IMAGINE")


def load_capsule(path, expected_sha256: str | None = None) -> dict:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"capsule hash mismatch: {digest}")
    cap = json.loads(raw.decode("utf-8"))
    cap["_sha256"] = digest
    return cap


def _direct_model(cap: dict) -> dict:
    d = cap["DIRECT"]["ridge"]
    return {"mean": np.array(d["mean"]), "sd": np.array(d["sd"]),
            "slope": np.array(d["slope"]), "intercept": float(d["intercept"])}


def weights(capsule, arm: str, opens_so_far, closes_so_far, tickers) -> np.ndarray:
    cap = load_capsule(capsule) if isinstance(capsule, (str, Path)) else capsule
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if list(tickers) != list(cap["tickers"]):
        raise ValueError("tickers must equal the capsule's alphabetical ticker list")
    O = np.array(opens_so_far, dtype=np.float64, copy=True)
    C = np.array(closes_so_far, dtype=np.float64, copy=True)
    n = len(cap["tickers"])
    if O.ndim != 2 or C.ndim != 2 or O.shape != C.shape or O.shape[1] != n:
        raise ValueError("opens/closes must both be (weeks, n_tickers)")
    if not (np.all(np.isfinite(O)) and np.all(np.isfinite(C)) and np.all(O > 0) and np.all(C > 0)):
        raise ValueError("prices must be finite and positive")
    if C.shape[0] < core.MIN_WEEKS:
        return np.zeros(n)
    if arm == "DIRECT":
        w = core.direct_weights(_direct_model(cap), O, C)
    else:
        w = core.policy_weights(cap[arm]["policy"], C)
    if not (w.ndim == 1 and w.size == n and np.all(w >= 0) and w.sum() <= 1.0 + 1e-12):
        raise AssertionError("invalid weight vector")
    return w
