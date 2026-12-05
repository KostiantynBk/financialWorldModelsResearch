import dataclasses
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adapt_policy_np as dep  # noqa: E402
from adaptsel import fitlib, ledger_np  # noqa: E402
from adaptsel.actor_torch import TorchActor, params_hash  # noqa: E402
from adaptsel.branches import graded_inputs, make_draws  # noqa: E402
from adaptsel.config import CONFIG  # noqa: E402
from adaptsel.ledger_torch import ledger_step, sparsemax  # noqa: E402
from adaptsel.train import train_arm  # noqa: E402
from fixtures import fabricated_prices, fake_aux  # noqa: E402


@pytest.fixture(scope="module")
def lib():
    o, c = fabricated_prices()
    aux = fake_aux()
    X = dep.price_shocks(o, c)
    S = dep.decision_states(X, aux)
    F = np.full(S.shape[:2] + (6,), np.nan)
    for t in range(12, X.shape[1]):
        F[:, t] = dep.state_features(S[:, t], aux)
    return {"open": o, "close": c, "aux": aux, "X": X, "S": S, "F": F}


@pytest.fixture(scope="module")
def world(lib):
    o, c = fabricated_prices(E=5, seed=777)
    X = dep.price_shocks(o, c)
    aux = fitlib.fit_aux(X)
    S = dep.decision_states(X, lib["aux"])
    return fitlib.build_world(X, S, lib["aux"], K=4)


# ---------------- simplex / ledger ----------------

def test_sparsemax_numpy_matches_torch_and_vertices():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(200, 7)) * rng.choice([0.01, 1, 10], size=(200, 1))
    np.testing.assert_allclose(dep.sparsemax_np(z), sparsemax(torch.tensor(z)).numpy(), atol=1e-14)
    for j in range(7):
        v = np.zeros((1, 7)); v[0, j] = 5.0
        p = dep.sparsemax_np(v)
        assert p[0, j] == 1.0 and np.all(p[0, np.arange(7) != j] == 0.0)


def _bisect_fill(C, H, a, c):
    keep, ac, s = a[0], a[1], a[2:]
    V = C + H.sum()
    if keep == 1.0:
        return C, H.copy(), 0.0
    lo, hi = 0.0, V / (1 - keep)
    g = lambda y: (1 - keep) * y + c * np.abs(keep * H + s * y - H).sum() - (1 - keep) * V  # noqa: E731
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    y = 0.5 * (lo + hi)
    D = keep * H + s * y
    return keep * C + ac * y, D, c * np.abs(D - H).sum()


def test_ledger_matches_independent_bisection_and_numpy():
    rng = np.random.default_rng(2)
    for _ in range(50):
        C = float(rng.uniform(0, 5000)); H = rng.uniform(0, 3000, 5) * (rng.random(5) < 0.7)
        a = dep.sparsemax_np(rng.normal(size=(1, 7)) * 2)[0]
        c_ref, D_ref, f_ref = _bisect_fill(C, H, a, 0.001)
        res = ledger_step(torch.tensor(np.array([C])), torch.tensor(H[None]), torch.tensor(a[None]),
                          torch.zeros(1, 5, dtype=torch.float64), torch.zeros(1, 5, dtype=torch.float64))
        np.testing.assert_allclose(res.fill.values.numpy()[0], D_ref, rtol=1e-10, atol=1e-8)
        assert res.fill.values.dtype == torch.float64
        np.testing.assert_allclose(res.fill.cash.numpy()[0], c_ref, atol=1e-8)
        cn, Dn, fn = ledger_np.fill_at_open(np.array([C]), H[None], a[None])
        np.testing.assert_allclose(Dn[0], D_ref, rtol=1e-10, atol=1e-8)
        # self-financing: post-fill value + fee == pre-fill value
        assert abs(cn[0] + Dn[0].sum() + fn[0] - (C + H.sum())) < 1e-8


def test_hold_is_bitwise_and_free():
    H = np.array([[123.4, 0.0, 77.7, 1.5, 9.0]]); C = np.array([55.5])
    a = np.array([[1.0, 0, 0, 0, 0, 0, 0]])
    gap = np.array([[0.01, -0.02, 0.0, 0.03, -0.01]])
    res = ledger_step(torch.tensor(C), torch.tensor(H), torch.tensor(a), torch.tensor(gap), torch.zeros(1, 5, dtype=torch.float64))
    assert res.fill.fee.item() == 0.0 and res.fill.cash.item() == C[0]
    assert torch.equal(res.fill.values, torch.tensor(H) * torch.exp(torch.tensor(gap)))


# ---------------- features / causality ----------------

def test_window_inputs_bitwise_equal_training_states(lib):
    X, aux = lib["X"], lib["aux"]
    for k in (12, 30, 71):
        lagwin, S = dep.window_inputs(lib["open"][:, k - 12:k], lib["close"][:, k - 12:k], aux)
        np.testing.assert_array_equal(S, lib["S"][:, k])
        np.testing.assert_array_equal(lagwin, X[:, k - 5:k])
    S = dep.init_state(X.shape[0], aux)
    for t in range(19, 30):
        S = dep.update_state(S, X[:, t, :, 0] + X[:, t, :, 1])
    np.testing.assert_array_equal(S, lib["S"][:, 30])


def test_time_invariance_same_window_same_action(lib):
    params = TorchActor(5, 32, 0.5, 50.0).numpy_params()
    pol = dep.ActorPolicy(params, lib["aux"])
    o, c = lib["open"], lib["close"]
    w1 = pol.act({"open_win": o[:1, 20:32], "close_win": c[:1, 20:32], "cash": [10_000.0], "stock_value_prevclose": np.zeros((1, 5))})
    # place the same 12 sessions at a different absolute position / different earlier history
    o2 = np.concatenate([o[1:2, :40], o[:1, 20:32]], axis=1); c2 = np.concatenate([c[1:2, :40], c[:1, 20:32]], axis=1)
    w2 = pol.act_prefix(o2, c2, np.array([10_000.0]), np.zeros((1, 5)))
    np.testing.assert_array_equal(w1["raw"], w2["raw"])


def test_decision_inputs_use_only_history_through_previous_close(lib):
    rng = np.random.default_rng(3)
    params = TorchActor(5, 32, 0.5, 50.0).numpy_params()
    pol = dep.ActorPolicy(params, lib["aux"])
    k = 30
    o, c = lib["open"].copy(), lib["close"].copy()
    cash = np.full(6, 5000.0); vals = rng.uniform(0, 1000, (6, 5))
    a1 = pol.act_prefix(o[:, :k], c[:, :k], cash, vals)["action"]
    o2, c2 = o.copy(), c.copy()
    o2[:, k:] *= 1.3; c2[:, k:] *= 0.7       # change session k and later
    a2 = pol.act_prefix(o2[:, :k], c2[:, :k], cash, vals)["action"]
    np.testing.assert_array_equal(a1, a2)
    c3 = c.copy(); c3[:, k - 1] *= 0.95       # change the previous close: must matter
    a3 = pol.act_prefix(o[:, :k], c3[:, :k], cash, vals)["action"]
    assert np.abs(a3 - a1).max() > 1e-6


def test_surprise_uses_predictor_before_the_day():
    aux = fake_aux()
    S = dep.init_state(1, aux)
    r = np.full((1, 5), -0.03)
    S1 = dep.update_state(S, r)
    expected = (-0.03 - aux["mu0"]) / math.sqrt(aux["var0"])
    assert abs(S1[0, dep.EL] - expected) < 1e-12


# ---------------- actor ----------------

def test_actor_numpy_matches_torch_equivariant_vectorised(lib):
    act = TorchActor(11, 32, 0.3, 50.0)
    params = act.numpy_params()
    pol = dep.ActorPolicy(params, lib["aux"])
    rng = np.random.default_rng(4)
    k = 40
    lagwin = lib["X"][:, k - 5:k]; S = lib["S"][:, k]
    cash = rng.uniform(0, 5000, 6); vals = rng.uniform(0, 2000, (6, 5))
    a_np = pol.act_from_inputs(lagwin, S, cash, vals)["action"]
    a_t = act(torch.tensor(lagwin), torch.tensor(dep.state_features(S, lib["aux"])), torch.tensor(cash), torch.tensor(vals))
    np.testing.assert_allclose(a_np, a_t.detach().numpy(), atol=1e-13)
    perm = np.array([3, 0, 4, 1, 2])
    a_p = pol.act_from_inputs(lagwin[:, :, perm], S, cash, vals[:, perm])["action"]
    np.testing.assert_allclose(a_p[:, 2:], a_np[:, 2:][:, perm], atol=1e-13)
    np.testing.assert_allclose(a_p[:, :2], a_np[:, :2], atol=1e-13)
    one = np.concatenate([pol.act_from_inputs(lagwin[i:i + 1], S[i:i + 1], cash[i:i + 1], vals[i:i + 1])["action"]
                          for i in range(6)])
    np.testing.assert_allclose(one, a_np, atol=1e-14)
    full = pol.act_prefix(lib["open"][:, :k], lib["close"][:, :k], cash, vals)["action"]
    np.testing.assert_allclose(full, a_np, atol=1e-14)


@pytest.mark.parametrize("target", ["hold", "cash", "full_one_stock", "full_invested"])
def test_exact_vertices_reachable(lib, target):
    params = {k: np.zeros_like(v) for k, v in TorchActor(1, 32, 1e-3, 50.0).numpy_params().items()}
    if target == "hold":
        params["bb2"] = np.array([5.0, -5.0])
    elif target == "cash":
        params["bb2"] = np.array([-5.0, 5.0])
    elif target == "full_invested":
        params["bb2"] = np.array([-5.0, -5.0])
    else:
        params["bb2"] = np.array([-5.0, -5.0])
        params["W1"][10, 0] = 50.0            # own-weight input
        params["b2"][0] = 0.0
        params["W2"][0, 0] = 50.0
        params["Ws"][0, 0] = 10.0
    pol = dep.ActorPolicy(params, lib["aux"])
    k = 30
    vals = np.zeros((6, 5)); vals[:, 2] = 1000.0
    out = pol.act_prefix(lib["open"][:, :k], lib["close"][:, :k], np.full(6, 1000.0), vals)
    a = out["action"]
    assert np.all(np.abs(out["w_cash"] + out["w"].sum(-1) - 1) <= 1e-12)
    if target == "hold":
        assert np.all(a[:, 0] == 1.0) and np.all(out["keep"] == 1.0) and np.all(out["w_cash"] == 1.0)
    elif target == "cash":
        assert np.all(a[:, 1] == 1.0)
    elif target == "full_invested":
        assert np.all(a[:, :2] == 0.0) and np.allclose(a[:, 2:].sum(-1), 1.0)
    else:
        assert np.all(a[:, 4] == 1.0)


def test_announced_equity():
    a = np.array([[0.5, 0.1, 0.4, 0, 0, 0, 0]])
    eq = dep.announced_equity(a, np.array([600.0]), np.array([[400.0, 0, 0, 0, 0]]))
    assert abs(eq[0] - (0.5 * 0.4 + 0.4)) < 1e-15


# ---------------- world / branches / draws ----------------

def test_world_matched_uniforms_whole_dates(world, lib):
    S = lib["S"][:, 30]
    u = np.array([0.0, 0.3, 0.6, 0.99, 0.5, 0.123])
    iu, _ = world.draw_index(S, u, conditional=False)
    np.testing.assert_array_equal(iu, np.floor(u * world.M).astype(int))
    ii, dist = world.draw_index(S, u, conditional=True)
    nb, d2 = world.neighbours(dep.state_features(S, lib["aux"]))
    assert np.all(np.diff(d2, axis=1) >= 0)
    np.testing.assert_array_equal(ii, nb[np.arange(6), np.floor(u * world.K).astype(int)])
    q = (dep.state_features(S, lib["aux"]) - world.key_mean) / world.key_std
    full = ((q[:, None] - world.keys[None]) ** 2).sum(-1)
    assert np.all(full[np.arange(6), ii] <= np.sort(full, 1)[:, world.K - 1] + 1e-15)
    Xs, idx, _ = world.sample(S, u, conditional=True)
    np.testing.assert_array_equal(Xs, world.outcomes[idx])     # whole cross-section from one date


def test_draws_matched_and_deterministic():
    d1 = make_draws(17, 61017, 240, 192, 48, 12, 71, 20)
    d2 = make_draws(17, 61017, 240, 192, 48, 12, 71, 20)
    d3 = make_draws(29, 61017, 240, 192, 48, 12, 71, 20)
    assert d1["sha256"] == d2["sha256"] != d3["sha256"]
    assert np.all(d1["mask"].sum(1) == 24)
    assert d1["k0"].min() >= 12 and d1["k0"].max() <= 52 and d1["k0"].max() + 19 <= 71
    assert set(np.unique(d1["k0"])) == set(range(12, 53))


def test_branches_replace_only_last_two(lib, world):
    X, S, F = lib["X"], lib["S"], lib["F"]
    ep = np.array([0, 1, 2, 3, 4, 5]); k0 = np.array([12, 20, 30, 40, 52, 33])
    mask = np.array([True, False, True, False, True, True]); u = np.random.default_rng(5).random((6, 2))
    R = graded_inputs(X, S, F, ep, k0, mask, u, None, "R", 20, 2, 5)
    I = graded_inputs(X, S, F, ep, k0, mask, u, world, "I", 20, 2, 5)
    U = graded_inputs(X, S, F, ep, k0, mask, u, world, "U", 20, 2, 5)
    for arm in (I, U):
        for t in range(3):
            np.testing.assert_array_equal(arm[t][:, :18], R[t][:, :18])
            np.testing.assert_array_equal(arm[t][~mask], R[t][~mask])
        assert arm[3]["replaced_rows"] == 4 and arm[3]["synthetic_transitions"] == 8
        # step 18 sees recorded history; step 19 sees the first synthetic session as its latest lag
        np.testing.assert_array_equal(arm[0][mask, 18], R[0][mask, 18])
        np.testing.assert_array_equal(arm[0][mask, 19, -1], arm[2][mask, 18])
        np.testing.assert_array_equal(arm[0][mask, 19, :-1], R[0][mask, 18, 1:])
    # recorded ground truth: step j shock is session k0+j
    for b in range(6):
        np.testing.assert_array_equal(R[2][b, 19], X[ep[b], k0[b] + 19])
    # U draws are floor(u*M) dates; I second draw is conditioned on the state after its own first
    rows = np.flatnonzero(mask)
    np.testing.assert_array_equal(U[2][rows, 18], world.outcomes[np.floor(u[rows, 0] * world.M).astype(int)])
    d0 = k0[rows] + 18
    np.testing.assert_array_equal(I[1][rows, 18], lib["F"][ep[rows], d0])      # recorded window state at d0
    Xs1, _, _ = world.sample(S[ep[rows], d0], u[rows, 0], True)
    np.testing.assert_array_equal(I[2][rows, 18], Xs1)
    Xw = np.concatenate([X[ep[rows][:, None], d0[:, None] + np.arange(-10, 0)], Xs1[:, None]], axis=1)
    S1 = dep.window_state(Xw[..., 0] + Xw[..., 1], lib["aux"])
    Xs2, _, _ = world.sample(S1, u[rows, 1], True)
    np.testing.assert_array_equal(I[2][rows, 19], Xs2)
    np.testing.assert_array_equal(I[1][rows, 19], dep.state_features(S1, lib["aux"]))


# ---------------- direct comparator ----------------

def test_direct_solver_optimal_and_hold_rule():
    rng = np.random.default_rng(6)
    P = 40
    mu = rng.normal(0.002, 0.01, (P, 5)); f2 = rng.uniform(1e-6, 1e-4, P); d2 = rng.uniform(1e-5, 1e-4, P)
    dp = {"feat_mean": np.zeros(36), "feat_std": np.ones(36), "beta": np.zeros(36), "intercept": 0.0,
          "horizon": 5.0, "fee_rate": 0.001, "solver_iters": 3000.0}
    pol = dep.DirectPolicy(dp, fake_aux())
    w = pol.solve(mu, f2, d2)
    assert np.all(w >= 0) and np.all(w.sum(-1) <= 1 + 1e-12)
    best = dep.direct_objective(w, mu, f2, d2, 5.0)
    for _ in range(300):
        cand = dep.project_capped_simplex(w + rng.normal(0, 0.05, w.shape))
        assert np.all(dep.direct_objective(cand, mu, f2, d2, 5.0) <= best + 1e-12)


def test_direct_fit_and_act(lib):
    X, S = lib["X"], lib["S"]
    dp = fitlib.fit_direct(X, S, lib["aux"], 5, 1000.0, (12, 67))
    assert dp["beta"].shape == (36,) and np.isfinite(dp["beta"]).all()
    pol = dep.DirectPolicy({k: v for k, v in dp.items() if not k.startswith("_")}, lib["aux"])
    out = pol.act_prefix(lib["open"][:, :30], lib["close"][:, :30], np.full(6, 10_000.0), np.zeros((6, 5)))
    a = out["action"]
    assert np.allclose(a.sum(-1), 1) and np.all(a >= 0)
    assert np.all((a[:, 0] == 1.0) | (a[:, 0] == 0.0))
    # with a near-zero forecast and an already-optimal book the cost-aware rule holds
    w_star = pol.solve(*pol.forecast(lib["X"][:, 25:30], lib["S"][:, 30])[:3])
    vals = w_star * 10_000.0
    out2 = pol.act_prefix(lib["open"][:, :30], lib["close"][:, :30], 10_000.0 - vals.sum(-1), vals)
    assert np.all(out2["action"][:, 0] == 1.0)


def test_direct_target_definition(lib):
    X = lib["X"]
    y = fitlib.direct_target(X, 20, 5)
    o, c = lib["open"], lib["close"]
    np.testing.assert_allclose(y, np.log(c[:, 24] / o[:, 20]), atol=1e-12)


# ---------------- training smoke (matched arms, determinism) ----------------

def test_training_smoke_matched(lib, world):
    cfg = dataclasses.replace(CONFIG, updates=2, batch=4, diag_every=1)
    draws = make_draws(17, cfg.draw_namespace, lib["X"].shape[0], cfg.updates, cfg.batch, 12, 71, 20)
    out = {a: train_arm(a, 17, cfg, lib["X"], lib["S"], lib["F"], world if a != "R" else None, draws) for a in "RIU"}
    assert len({r["init_hash"] for r in out.values()}) == 1
    for k in ("updates", "rows", "graded_transitions", "optimizer_steps", "scheduled_mask_rows"):
        assert len({r["budget"][k] for r in out.values()}) == 1
    assert out["R"]["budget"]["synthetic_transitions"] == 0
    assert out["I"]["budget"]["replaced_rows"] == out["U"]["budget"]["replaced_rows"] == 4
    assert out["I"]["budget"]["synthetic_transitions"] == 8
    again = train_arm("I", 17, cfg, lib["X"], lib["S"], lib["F"], world, draws)
    assert again["final_hash"] == out["I"]["final_hash"]
    assert out["I"]["final_hash"] != out["I"]["init_hash"]
    pol = dep.ActorPolicy(out["I"]["params"], lib["aux"])
    assert params_hash(pol.params) == out["I"]["final_hash"]


# ---------------- evaluator sleeve API ----------------

def _evaluator_fill(C, H, keep, w_cash, w, c=0.001):
    """Evaluator statement: D=keep*H+w*Y, cash=keep*C+w_cash*Y, Y + c*sum|D-H| = (1-keep)*V (bisection)."""
    V = C + H.sum()
    lo, hi = 0.0, (1 - keep) * V
    for _ in range(300):
        Y = 0.5 * (lo + hi)
        g = Y + c * np.abs(keep * H + w * Y - H).sum() - (1 - keep) * V
        lo, hi = (Y, hi) if g < 0 else (lo, Y)
    Y = 0.5 * (lo + hi)
    return keep * C + w_cash * Y, keep * H + w * Y


def test_sleeve_conversion_matches_evaluator_semantics():
    rng = np.random.default_rng(9)
    raw = dep.sparsemax_np(rng.normal(size=(40, 7)) * 2)
    raw[0] = [1, 0, 0, 0, 0, 0, 0]
    out = dep.to_sleeve({"action": raw})
    assert np.all(np.abs(out["w_cash"] + out["w"].sum(-1) - 1) <= 1e-12) and np.all(out["w"] >= 0)
    assert out["keep"][0] == 1.0 and out["w_cash"][0] == 1.0
    for b in range(1, 40):
        C = float(rng.uniform(0, 5000)); H = rng.uniform(0, 3000, 5)
        c_ev, D_ev = _evaluator_fill(C, H, out["keep"][b], out["w_cash"][b], out["w"][b])
        c_me, D_me, _ = ledger_np.fill_at_open(np.array([C]), H[None], raw[b:b + 1])
        np.testing.assert_allclose(D_me[0], D_ev, rtol=1e-9, atol=1e-7)
        assert abs(c_me[0] - c_ev) < 1e-7
    eq = dep.announced_equity(raw[1:2], np.array([600.0]), np.array([[400.0, 0, 0, 0, 0]]))
    k, wc = out["keep"][1], out["w_cash"][1]
    assert abs(eq[0] - (1 - k * 0.6 - (1 - k) * wc)) < 1e-12


def test_capsule_load_entry_point(tmp_path, lib):
    import importlib.util
    import json
    import shutil
    act = TorchActor(3, 32, 0.3, 50.0)
    d = tmp_path / "I17"
    d.mkdir()
    shutil.copy2(dep.__file__, d / "policy.py")
    np.savez(d / "aux.npz", **{k: np.float64(v) for k, v in lib["aux"].items()})
    np.savez(d / "weights.npz", **act.numpy_params())
    json.dump({"policy_id": "I17", "treatment": "I", "window": 12}, open(d / "manifest.json", "w"))
    spec = importlib.util.spec_from_file_location("cap", d / "policy.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    obj = mod.load(str(d))
    obs = {"open_win": lib["open"][:, 18:30], "close_win": lib["close"][:, 18:30], "cash": np.full(6, 7000.0),
           "stock_value_prevclose": np.full((6, 5), 600.0), "shares": np.full((6, 5), 6.0), "nav_prevclose": np.full(6, 10_000.0)}
    out = obj.act(obs)
    ref = dep.ActorPolicy(act.numpy_params(), lib["aux"]).act(obs)
    np.testing.assert_array_equal(out["raw"], ref["raw"])
    with pytest.raises(ValueError):
        obj.act(dict(obs, open_win=lib["open"][:, 19:30], close_win=lib["close"][:, 19:30]))
    with pytest.raises(ValueError):
        obj.act(dict(obs, nav_prevclose=np.full(6, 12_000.0)))


def test_book_rounding_tolerance(lib):
    pol = dep.ActorPolicy(TorchActor(2, 32, 0.3, 50.0).numpy_params(), lib["aux"])
    vals = np.full((6, 5), 2000.0)
    out = pol.act_prefix(lib["open"][:, :30], lib["close"][:, :30], np.full(6, -1e-12), vals)
    ref = pol.act_prefix(lib["open"][:, :30], lib["close"][:, :30], np.zeros(6), vals)
    np.testing.assert_array_equal(out["raw"], ref["raw"])
    with pytest.raises(ValueError):
        pol.act_prefix(lib["open"][:, :30], lib["close"][:, :30], np.full(6, -1.0), vals)
