"""Sequential, vectorized account simulation for one policy over B accounts (= groups x branches).

Decision k (k=12..71, ordinal j=k-12): the policy sees ONLY prices through close k-1 plus its own
book; fills at open k; account is marked at close k. Opening gap belongs to old holdings, the
post-fill body to the new book. Cash $10,000 after close 11, no positions before. Price-taker.

Capsule policies run in an isolated subprocess (host.py). Observations are deduplicated by exact
bytes before inference, so byte-identical inputs receive byte-identical actions; the number of
unique observations per decision is recorded (prefix-equivalence evidence).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np

from . import ledger
from .host import OBS_KEYS, read_msg, write_msg

K0, T, N = 12, 72, 5
NDEC = T - K0
CASH0 = 10000.0
SUM_TOL = 1e-9
HOST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "host.py")


class ActionError(ValueError):
    pass


def validate(res, B):
    try:
        keep = np.asarray(res["keep"], dtype=np.float64).reshape(B)
        w_cash = np.asarray(res["w_cash"], dtype=np.float64).reshape(B)
        w = np.asarray(res["w"], dtype=np.float64).reshape(B, N)
    except Exception as exc:  # shape problems
        raise ActionError(f"bad action shapes: {exc}") from exc
    if not (np.all(np.isfinite(keep)) and np.all(np.isfinite(w_cash)) and np.all(np.isfinite(w))):
        raise ActionError("non-finite action")
    if np.any(keep < 0) or np.any(keep > 1) or np.any(w < 0) or np.any(w_cash < 0):
        raise ActionError("action out of bounds")
    s = w_cash + w.sum(axis=1)
    resid = np.abs(s - 1.0)
    if np.any(resid > SUM_TOL):
        raise ActionError(f"sleeve weights do not sum to 1 (max residual {resid.max():.3e})")
    # numeric-only normalization within tolerance (recorded); never a substantive repair
    w_cash, w = w_cash / s, w / s[:, None]
    raw = res.get("raw")
    raw = None if raw is None else np.asarray(raw, dtype=np.float64).reshape(B, -1)
    return keep, w_cash, w, raw, float(resid.max())


class PolicyClient:
    """Capsule inference in a separate python -I -B process; sockets/writes/scorer folder blocked."""

    def __init__(self, capsule_dir, forbidden_root, log_path=None):
        self.capsule_dir = os.path.abspath(capsule_dir)
        self._log = open(log_path, "xb") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen([sys.executable, "-I", "-B", HOST, self.capsule_dir,
                                      os.path.abspath(forbidden_root)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                     cwd=self.capsule_dir)
        hello = read_msg(self.proc.stdout)
        if hello is None:
            raise RuntimeError(f"policy host failed to start for {capsule_dir}")
        self.manifest_sha256 = str(hello["manifest_sha256"])
        self.policy_id = str(hello["policy_id"])
        self.calls = 0

    def act(self, obs, j=None):
        write_msg(self.proc.stdin, {k: obs[k] for k in OBS_KEYS})
        res = read_msg(self.proc.stdout)
        if res is None:
            raise RuntimeError("policy host died")
        self.calls += 1
        return res

    def close(self):
        try:
            self.proc.stdin.write(b"\x00" * 8)
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            if self._log is not subprocess.DEVNULL:
                self._log.close()


def make_obs(opn, close, k, shares, cash, window):
    """Observation for decision k: sessions [k-window, k-1] (window=None -> full prefix 0..k-1)."""
    lo = 0 if window is None else k - window
    if lo < 0:
        raise ValueError("window longer than available history")
    cp = close[:, k - 1, :]
    sv = shares * cp
    return {
        "open_win": np.ascontiguousarray(opn[:, lo:k, :]),
        "close_win": np.ascontiguousarray(close[:, lo:k, :]),
        "shares": np.ascontiguousarray(shares),
        "cash": np.ascontiguousarray(cash),
        "stock_value_prevclose": sv,
        "nav_prevclose": sv.sum(axis=1) + cash,
    }


def _row_keys(obs):
    B = obs["cash"].shape[0]
    keys = []
    for b in range(B):
        h = hashlib.sha256()
        for k in OBS_KEYS:
            h.update(np.ascontiguousarray(obs[k][b]).tobytes())
        keys.append(h.digest())
    return keys


def run_policy(policy, opn, close, window=12, dedup=True, isolated=True):
    """policy: PolicyClient (isolated=True, gets windowed obs, dedup) or comparator with act(obs, j)
    (isolated=False, full causal prefix). opn/close [B,T,N]. Returns trace dict."""
    opn = np.asarray(opn, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    B = opn.shape[0]
    if opn.shape != (B, T, N) or close.shape != (B, T, N):
        raise ValueError("price arrays must be [B,72,5]")
    if not (np.all(opn > 0) and np.all(close > 0)):
        raise ValueError("non-positive prices")
    shares = np.zeros((B, N))
    cash = np.full(B, CASH0)
    tr = {k: np.zeros((B, NDEC)) for k in (
        "keep", "w_cash", "announced_equity", "cashweight_prevclose", "nav_prevclose", "fee",
        "buy_notional", "sell_notional", "turnover", "nav_open_pre", "nav_open_post", "nav_close",
        "cash_after", "exposure_open_post", "exposure_close", "hhi_nav_close", "maxw_nav_close",
        "identity_residual", "selffinance_residual")}
    for k in ("w", "shares_before", "shares_after", "orders_shares", "stock_before_open",
              "stock_after_open", "stock_close"):
        tr[k] = np.zeros((B, NDEC, N))
    raws, unique_obs, sum_resid = [], np.zeros(NDEC, dtype=np.int64), 0.0
    for j in range(NDEC):
        k = K0 + j
        obs = make_obs(opn, close, k, shares, cash, window if isolated else None)
        if isolated and dedup:
            keys = _row_keys(obs)
            uniq, first, inv = {}, [], np.empty(B, dtype=np.int64)
            for b, kk in enumerate(keys):
                if kk not in uniq:
                    uniq[kk] = len(first)
                    first.append(b)
                inv[b] = uniq[kk]
            first = np.array(first)
            sub = {kk: v[first] for kk, v in obs.items()}
            res_u = policy.act(sub, None)
            keep_u, wc_u, w_u, raw_u, r = validate(res_u, len(first))
            keep, w_cash, w = keep_u[inv], wc_u[inv], w_u[inv]
            raw = None if raw_u is None else raw_u[inv]
            unique_obs[j] = len(first)
        else:
            keep, w_cash, w, raw, r = validate(policy.act(obs, j), B)
            unique_obs[j] = -1
        sum_resid = max(sum_resid, r)
        ann, cw, navp = ledger.announced_equity(shares, cash, close[:, k - 1, :], keep, w_cash)
        f = ledger.fill(shares, cash, opn[:, k, :], keep, w_cash, w)
        tr["shares_before"][:, j] = shares
        shares, cash = f["shares_after"], f["cash_after"]
        sc = shares * close[:, k, :]
        navc = sc.sum(axis=1) + cash
        if not np.all(navc > 0):
            raise ValueError("non-positive NAV at close")
        wn = sc / navc[:, None]
        tr["keep"][:, j], tr["w_cash"][:, j], tr["w"][:, j] = keep, w_cash, w
        tr["announced_equity"][:, j], tr["cashweight_prevclose"][:, j] = ann, cw
        tr["nav_prevclose"][:, j] = navp
        tr["shares_after"][:, j], tr["orders_shares"][:, j] = shares, f["dshares"]
        tr["stock_before_open"][:, j], tr["stock_after_open"][:, j] = f["stock_before"], f["stock_after"]
        tr["stock_close"][:, j] = sc
        for key in ("fee", "buy_notional", "sell_notional", "nav_open_pre", "nav_open_post",
                    "identity_residual", "selffinance_residual"):
            tr[key][:, j] = f[key]
        tr["turnover"][:, j] = (f["buy_notional"] + f["sell_notional"]) / f["nav_open_pre"]
        tr["cash_after"][:, j] = cash
        tr["nav_close"][:, j] = navc
        tr["exposure_open_post"][:, j] = f["stock_after"].sum(axis=1) / f["nav_open_post"]
        tr["exposure_close"][:, j] = wn.sum(axis=1)
        tr["hhi_nav_close"][:, j] = (wn ** 2).sum(axis=1)
        tr["maxw_nav_close"][:, j] = wn.max(axis=1)
        if raw is not None:
            raws.append(raw)
    if raws:
        if len(raws) != NDEC:
            raise ActionError("raw output provided on some decisions only")
        tr["raw"] = np.stack(raws, axis=1)
    tr["unique_obs_per_decision"] = unique_obs
    tr["max_sleeve_sum_residual"] = np.array(sum_resid)
    return tr
