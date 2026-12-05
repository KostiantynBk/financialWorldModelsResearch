import numpy as np

from tb import config as K
from tb.allocate import solve_target
from tb.features import observed_returns, feature_tensor
from tb.generate import draw_primitives, build_market
from tb.ledger import run_account, forecast_target_fn
from tb.model import base_forecasts, base_errors, arm_forecasts


PARAMS = {"feature_mean": np.array([0.0, 4e-4, 4e-4, 4e-4]), "feature_sd": np.array([1.0, 0.006, 0.004, 0.003]),
          "beta_std": np.array([0.0012, 0.001, 0.0005, 0.0002]), "intercept": 4e-4}


def test_observed_returns_recover_truth(tiny_market):
    prims, pers, m = tiny_market
    g, b = observed_returns(m["O"], m["C"])
    assert np.max(np.abs(b - m["b_true"])) < 1e-12
    assert np.max(np.abs(g - prims["gap"])) < 1e-12
    assert np.all(np.sign(g) == np.sign(prims["gap"]))


def test_feature_values(tiny_market):
    _, _, m = tiny_market
    g, b = observed_returns(m["O"], m["C"])
    X = feature_tensor(m["O"], m["C"])
    e, t, i = 2, 10, 4
    assert X[e, t, i, 0] == np.sign(g[e, t - 1, i])
    assert X[e, t, i, 1] == b[e, t - 1, i]
    assert abs(X[e, t, i, 2] - np.mean(b[e, t - 3:t, i])) < 1e-18
    assert abs(X[e, t, i, 3] - np.mean(b[e, t - 1, :])) < 1e-18
    assert np.all(np.isnan(X[:, :3])) and not np.any(np.isnan(X[:, 3:]))


def _perturb_from(O, C, k):
    O2, C2 = O.copy(), C.copy()
    O2[:, k:] *= 1.37
    C2[:, k:] *= 0.61
    return O2, C2


def test_no_lookahead_features_forecasts_errors(tiny_market):
    _, _, m = tiny_market
    for k in (3, 8, 20, 71):
        O2, C2 = _perturb_from(m["O"], m["C"], k)
        X1, X2 = feature_tensor(m["O"], m["C"]), feature_tensor(O2, C2)
        assert np.array_equal(X1[:, :k + 1], X2[:, :k + 1], equal_nan=True)
        mu1, mu2 = base_forecasts(PARAMS, m["O"], m["C"]), base_forecasts(PARAMS, O2, C2)
        assert np.array_equal(mu1[:, :k + 1], mu2[:, :k + 1], equal_nan=True)
        e1, e2 = base_errors(mu1, m["O"], m["C"]), base_errors(mu2, O2, C2)
        f1, f2 = arm_forecasts(mu1, e1, 0.3), arm_forecasts(mu2, e2, 0.3)
        for a in ("OFF", "ON", "CAL"):
            assert np.array_equal(f1[a][:, :k + 1], f2[a][:, :k + 1], equal_nan=True)


def test_decision_ignores_open_and_later(tiny_market):
    _, _, m = tiny_market
    mu = base_forecasts(PARAMS, m["O"], m["C"])
    fc = arm_forecasts(mu, base_errors(mu, m["O"], m["C"]), 1.0)["ON"][0, 8:72]
    tr1 = run_account(forecast_target_fn(fc), m["O"][0], m["C"][0])
    k = 30
    O2, C2 = m["O"][0].copy(), m["C"][0].copy()
    O2[k:] *= 1.05               # open of day k and everything after change
    C2[k:] *= 0.9
    tr2 = run_account(forecast_target_fn(fc), O2, C2)
    j = k - 8
    # target for fill at open k is fixed at close k-1: identical despite changed open k
    assert np.array_equal(tr1["target"][:j + 1], tr2["target"][:j + 1])
    assert np.array_equal(tr1["w0"][:j + 1], tr2["w0"][:j + 1])
