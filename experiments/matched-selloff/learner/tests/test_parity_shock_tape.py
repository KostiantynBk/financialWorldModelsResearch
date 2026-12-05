"""Inference/training parity on a SEPARATE fabricated tape with a planted common selloff at tau=30
(invented here; not the study generator). Deployed obs path (raw price windows -> numpy policy -> numpy
ledger) must equal the training path (decision-indexed states -> torch actor -> torch ledger) at every
decision 12..71 incl. tau+1, tau+2, ..., and on synthetic I/U branch steps rebuilt as price windows."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adapt_policy_np as dep  # noqa: E402
from adaptsel import fitlib, ledger_np  # noqa: E402
from adaptsel.actor_torch import TorchActor  # noqa: E402
from adaptsel.branches import graded_inputs, recorded_step_inputs  # noqa: E402
from adaptsel.ledger_torch import ledger_step  # noqa: E402
from fixtures import fabricated_prices, fake_aux  # noqa: E402

TAU = 30


def shock_tape(E=3, seed=515):
    rng = np.random.default_rng(seed)
    T, N = 72, 5
    common = rng.normal(0, 0.003, (E, T, 1)) * np.where(np.arange(T)[None, :, None] > TAU, 3.0, 1.0)
    r = 0.0005 + common + rng.normal(0, 0.006, (E, T, N))
    r[:, TAU] = -0.06 + rng.normal(0, 0.001, (E, N))
    g = 0.25 * r + rng.normal(0, 0.001, (E, T, N))
    o = np.empty((E, T, N)); c = np.empty((E, T, N)); prev = np.full((E, N), 100.0)
    for t in range(T):
        o[:, t] = prev * np.exp(g[:, t]); c[:, t] = prev * np.exp(r[:, t]); prev = c[:, t]
    return o, c


def _training_arrays(o, c, aux):
    X = dep.price_shocks(o, c)
    S = dep.decision_states(X, aux)
    F = np.full(S.shape[:2] + (6,), np.nan)
    for t in range(12, 72):
        F[:, t] = dep.state_features(S[:, t], aux)
    return X, S, F


def test_full_episode_parity_through_shock():
    aux = fake_aux()
    o, c = shock_tape()
    X, S, F = _training_arrays(o, c, aux)
    act = TorchActor(29, 32, 0.4, 50.0)
    pol = dep.ActorPolicy(act.numpy_params(), aux)
    E = o.shape[0]
    cash_t = torch.full((E,), 10_000.0, dtype=torch.float64); val_t = torch.zeros((E, 5), dtype=torch.float64)
    cash_n = np.full(E, 10_000.0); val_n = np.zeros((E, 5))
    seen_shock = False
    for k in range(12, 72):
        lw, cm, sh = recorded_step_inputs(X, F, np.arange(E), np.full(E, k), 5)
        with torch.no_grad():
            a_t = act(torch.tensor(lw), torch.tensor(cm), cash_t, val_t)
        obs = {"open_win": o[:, k - 12:k], "close_win": c[:, k - 12:k], "cash": cash_n, "stock_value_prevclose": val_n,
               "nav_prevclose": cash_n + val_n.sum(-1)}
        out = pol.act(obs)
        np.testing.assert_allclose(out["raw"], a_t.numpy(), atol=1e-12, rtol=0)
        if k in (TAU + 1, TAU + 2):
            assert out["common_features"][:, 0].max() < -2.0 or k == TAU + 2   # shock visible at tau+1
            seen_shock = True
        res = ledger_step(cash_t, val_t, a_t, torch.tensor(sh[..., 0]), torch.tensor(sh[..., 1]))
        cash_t, val_t = res.cash, res.values
        cash_n, val_n, _, _ = ledger_np.step(cash_n, val_n, out["raw"], X[:, k, :, 0], X[:, k, :, 1])
        np.testing.assert_allclose(val_n, val_t.numpy(), rtol=1e-11, atol=1e-8)
    assert seen_shock


def test_direct_parity_through_shock():
    aux = fake_aux()
    o, c = shock_tape()
    X, S, F = _training_arrays(o, c, aux)
    fo, fc = fabricated_prices(E=4, seed=31)
    Xf = dep.price_shocks(fo, fc)
    dp = fitlib.fit_direct(Xf, dep.decision_states(Xf, aux), aux, 5, 1000.0, (12, 67))
    pol = dep.DirectPolicy({k: v for k, v in dp.items() if not k.startswith("_")}, aux)
    cash = np.full(3, 10_000.0); vals = np.zeros((3, 5))
    for k in range(12, 72):
        ref = pol.act_from_inputs(X[:, k - 5:k], S[:, k], cash, vals)
        out = pol.act({"open_win": o[:, k - 12:k], "close_win": c[:, k - 12:k], "cash": cash, "stock_value_prevclose": vals})
        np.testing.assert_array_equal(out["raw"], ref["action"])
        cash, vals, _, _ = ledger_np.step(cash, vals, out["raw"], X[:, k, :, 0], X[:, k, :, 1])


def test_synthetic_branch_inputs_equal_deployed_windows():
    """Branch steps at tau+1 (k0+18) and tau+2 (k0+19): training inputs == deployed window path on a price
    tape rebuilt from the recorded prefix plus the drawn synthetic sessions."""
    aux = fake_aux()
    o, c = shock_tape()
    X, S, F = _training_arrays(o, c, aux)
    fo, fc = fabricated_prices(E=4, seed=32)
    Xf = dep.price_shocks(fo, fc)
    world = fitlib.build_world(Xf, dep.decision_states(Xf, aux), aux, K=8)
    ep = np.array([0, 1, 2]); k0 = np.full(3, TAU + 1 - 18); mask = np.ones(3, bool)
    u = np.random.default_rng(4).random((3, 2))
    for arm in ("I", "U"):
        lw, cm, sh, _ = graded_inputs(X, S, F, ep, k0, mask, u, world, arm, 20, 2, 5)
        oo, cc = o.copy(), c.copy()
        d0 = TAU + 1
        for s in range(2):                       # write synthetic sessions d0, d0+1 into a price tape
            d = d0 + s
            oo[:, d] = cc[:, d - 1] * np.exp(sh[:, 18 + s, :, 0])
            cc[:, d] = oo[:, d] * np.exp(sh[:, 18 + s, :, 1])
        for s, d in enumerate((d0, d0 + 1)):
            lagwin, Sd = dep.window_inputs(oo[:, d - 12:d], cc[:, d - 12:d], aux)
            np.testing.assert_allclose(lagwin, lw[:, 18 + s], atol=1e-14, rtol=0)
            np.testing.assert_allclose(dep.state_features(Sd, aux), cm[:, 18 + s], atol=1e-12, rtol=0)
