import numpy as np

from tb.model import fit_ridge, predict_ridge, fit_beta, arm_forecasts, base_errors, fit_rows
from tb.features import observed_returns
from tb.generate import draw_primitives, build_market


def test_ridge_matches_augmented_lstsq():
    rng = np.random.Generator(np.random.PCG64(777))
    X = rng.normal(size=(500, 4)) * [1, 0.01, 0.005, 0.003] + [0.1, 0.0, 0.001, 0.0]
    y = 0.3 + X @ [0.002, 0.5, -0.4, 0.2] + rng.normal(size=500) * 0.01
    p = fit_ridge(X, y, 20.0)
    Z = (X - X.mean(0)) / X.std(0)
    A = np.vstack([np.hstack([np.ones((500, 1)), Z]), np.hstack([np.zeros((4, 1)), np.sqrt(20) * np.eye(4)])])
    sol = np.linalg.lstsq(A, np.concatenate([y, np.zeros(4)]), rcond=None)[0]
    assert abs(sol[0] - p["intercept"]) < 1e-12
    assert np.max(np.abs(sol[1:] - p["beta_std"])) < 1e-12
    # intercept unpenalized: shifting y shifts only the intercept
    p2 = fit_ridge(X, y + 5.0, 20.0)
    assert np.allclose(p2["beta_std"], p["beta_std"], atol=1e-13, rtol=0)
    assert abs(p2["intercept"] - p["intercept"] - 5.0) < 1e-12
    assert np.allclose(predict_ridge(p, X), sol[0] + Z @ sol[1:], atol=1e-12, rtol=0)


def test_fit_rows_count():
    prims = draw_primitives(101, 4)
    m = build_market(prims, np.array([True, True, False, False]))
    X, y = fit_rows(m["O"], m["C"], 3)
    assert X.shape == (4 * 69 * 5, 4) and y.shape == (4 * 69 * 5,)
    assert not np.any(np.isnan(X))


def test_beta_formula_and_arms():
    rng = np.random.Generator(np.random.PCG64(102))
    E, T, N = 2, 72, 5
    O = 100 * np.exp(rng.normal(size=(E, T, N)) * 0.01)
    C = O * (1 + rng.normal(size=(E, T, N)) * 0.01)
    mu = np.full((E, T, N), np.nan)
    mu[:, 3:] = rng.normal(size=(E, T - 3, N)) * 0.001
    _, b = observed_returns(O, C)
    e = b - mu
    num = sum(e[x, t - 1, i] * e[x, t, i] for x in range(E) for t in range(4, 72) for i in range(N))
    den = sum(e[x, t - 1, i] ** 2 for x in range(E) for t in range(4, 72) for i in range(N))
    r = fit_beta(mu, O, C, 4)
    assert abs(r["beta"] - num / den) < 1e-12 and r["n_rows"] == E * 68 * N
    ee = base_errors(mu, O, C)
    fc = arm_forecasts(mu, ee, 0.25)
    assert np.array_equal(fc["OFF"][:, 10], mu[:, 10])
    assert np.array_equal(fc["ON"][:, 10], mu[:, 10] + ee[:, 9])     # unit strength, base error
    assert np.array_equal(fc["CAL"][:, 10], mu[:, 10] + 0.25 * ee[:, 9])
    assert np.all(np.isnan(fc["ON"][:, :4]))
