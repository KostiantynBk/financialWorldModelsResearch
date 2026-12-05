"""Matched training draws and per-example inputs (recorded, or recorded + 2 terminal model steps).

No simulated step is ever followed by a recorded step (no splice back onto the original future)."""

from __future__ import annotations

import hashlib

import numpy as np

import adapt_policy_np as dep


def make_draws(seed: int, namespace: int, n_episodes: int, updates: int, batch: int, first_decision: int,
               last_decision: int, horizon: int) -> dict:
    """All training draws for one seed (shared by R, I, U), in a fixed order."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, namespace])))
    ep = rng.integers(0, n_episodes, size=(updates, batch))
    k0 = rng.integers(first_decision, last_decision - horizon + 2, size=(updates, batch))  # k0+horizon-1 <= last
    mask = np.zeros((updates, batch), dtype=bool)
    for u in range(updates):
        mask[u] = rng.permutation(batch) < batch // 2
    uni = rng.random((updates, batch, 2))
    h = hashlib.sha256()
    for a in (ep, k0, mask, uni):
        h.update(np.ascontiguousarray(a).tobytes())
    return {"ep": ep, "k0": k0, "mask": mask, "u": uni, "sha256": h.hexdigest()}


def recorded_step_inputs(X, F, ep, d, L):
    """Inputs for decision d (vector) on recorded episodes: lag window, common features, shock.
    F is decision-indexed (features of decision d's own 12-session window)."""
    idx = d[:, None] + np.arange(-L, 0)
    lagwin = X[ep[:, None], idx]                 # [B, L, N, 2]
    common = F[ep, d]                            # [B, 6]
    shock = X[ep, d]                             # [B, N, 2]
    return lagwin, common, shock


def graded_inputs(X, S, F, ep, k0, mask, u, world, arm, horizon, n_tail, L):
    """-> lagwins [B, H, L, N, 2], commons [B, H, 6], shocks [B, H, N, 2], info.

    S, F are decision-indexed window states/features. R: all recorded. I (conditional) / U
    (unconditional): rows with mask=True have their last n_tail transitions replaced by model
    sessions. Before each synthetic step the decision's window state is recomputed from the
    trailing window of returns, which includes the earlier synthetic session(s) (I conditions its
    second draw on its own first). Uniform u[:, j] drives draw j identically for I and U."""
    B = len(ep)
    W = dep.WINDOW
    lagwins = np.empty((B, horizon, L) + X.shape[2:], dtype=np.float64)
    commons = np.empty((B, horizon, dep.N_COMMON), dtype=np.float64)
    shocks = np.empty((B, horizon) + X.shape[2:], dtype=np.float64)
    for j in range(horizon):
        lagwins[:, j], commons[:, j], shocks[:, j] = recorded_step_inputs(X, F, ep, k0 + j, L)
    info = {"replaced_rows": 0, "synthetic_transitions": 0, "idx": [], "dist": []}
    if arm == "R" or not mask.any():
        return lagwins, commons, shocks, info
    rows = np.flatnonzero(mask)
    j0 = horizon - n_tail
    d0 = k0[rows] + j0
    Xw = X[ep[rows][:, None], d0[:, None] + np.arange(-(W - 1), 0)]   # recorded sessions d0-W+1..d0-1
    for s in range(n_tail):
        j = j0 + s
        S_dec = dep.window_state(Xw[..., 0] + Xw[..., 1], world.aux)
        lagwins[rows, j] = Xw[:, -L:]
        commons[rows, j] = dep.state_features(S_dec, world.aux)
        Xs, idx, dist = world.sample(S_dec, u[rows, s], conditional=(arm == "I"))
        shocks[rows, j] = Xs
        Xw = np.concatenate([Xw[:, 1:], Xs[:, None]], axis=1)
        info["idx"].append(idx)
        if dist is not None:
            info["dist"].append(dist)
    info["replaced_rows"] = int(len(rows))
    info["synthetic_transitions"] = int(len(rows) * n_tail)
    return lagwins, commons, shocks, info
