import numpy as np
from scipy.optimize import minimize

from tb.allocate import solve_target, objective, is_hold

K_, C_ = 0.012, 0.001


def bisect_solver(f, w0):
    """Independent: bisection on lambda to machine precision."""
    def w_of(lam):
        a = f - lam
        out = np.empty_like(f)
        for i in range(len(f)):
            up, dn = (a[i] - C_) / K_, (a[i] + C_) / K_
            out[i] = up if up > w0[i] else (max(dn, 0.0) if dn < w0[i] else w0[i])
        return out
    if w_of(0.0).sum() <= 1:
        return w_of(0.0)
    lo, hi = 0.0, float(np.max(f) + C_ + 1.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if w_of(mid).sum() > 1:
            lo = mid
        else:
            hi = mid
    return w_of(hi)


def scipy_split(f, w0):
    """Smooth split formulation w = w0 + u - d with u,d >= 0, solved by SLSQP."""
    n = len(f)
    def neg(x):
        u, d = x[:n], x[n:]
        w = w0 + u - d
        return -(f @ w - 0.5 * K_ * w @ w - C_ * (u.sum() + d.sum()))
    def grad(x):
        u, d = x[:n], x[n:]
        w = w0 + u - d
        gw = f - K_ * w
        return -np.concatenate([gw - C_, -gw - C_])
    cons = [{"type": "ineq", "fun": lambda x: 1.0 - (w0 + x[:n] - x[n:]).sum()},
            {"type": "ineq", "fun": lambda x: w0 + x[:n] - x[n:]}]
    r = minimize(neg, np.zeros(2 * n), jac=grad, bounds=[(0, None)] * (2 * n), constraints=cons,
                 method="SLSQP", options={"ftol": 1e-16, "maxiter": 1000})
    return w0 + r.x[:n] - r.x[n:]


def random_case(rng):
    f = rng.normal(size=5) * rng.choice([0.002, 0.006, 0.015])
    kind = rng.integers(0, 3)
    if kind == 0:
        w0 = np.zeros(5)
    else:
        w0 = rng.dirichlet(np.ones(5)) * (1.0 if kind == 1 else rng.random())
    return f, w0


def test_matches_independent_solvers():
    rng = np.random.Generator(np.random.PCG64(103))
    for _ in range(400):
        f, w0 = random_case(rng)
        w = solve_target(f, w0)
        assert np.all(w >= 0) and w.sum() <= 1.0
        wb = bisect_solver(f, w0)
        assert np.max(np.abs(w - wb)) < 1e-10
        ws = scipy_split(f, w0)
        wf = np.clip(ws, 0, None)
        wf = wf / max(1.0, wf.sum())            # project SLSQP point onto the feasible set
        assert objective(w, f, w0) >= objective(wf, f, w0) - 1e-12
        assert np.max(np.abs(w - ws)) < 1e-5


def test_kkt_and_perturbation_optimality():
    rng = np.random.Generator(np.random.PCG64(104))
    for _ in range(200):
        f, w0 = random_case(rng)
        w = solve_target(f, w0)
        best = objective(w, f, w0)
        for _ in range(50):
            v = np.clip(w + rng.normal(size=5) * 1e-3, 0, None)
            if v.sum() > 1:
                v = v / v.sum()
            assert objective(v, f, w0) <= best + 1e-15


def test_exact_hold_and_trivial_cases():
    w0 = np.array([0.2, 0.2, 0.2, 0.2, 0.1])
    f = K_ * w0 + 0.0005          # inside dead band (|f - k w0| < c), budget slack
    w = solve_target(f, w0)
    assert np.array_equal(w, w0) and is_hold(w, w0)
    assert np.array_equal(solve_target(np.full(5, -0.01), np.zeros(5)), np.zeros(5))
    w = solve_target(np.full(5, 0.05), np.zeros(5))
    assert abs(w.sum() - 1.0) < 1e-15 and np.allclose(w, 0.2, atol=1e-15)
    # budget-binding when fully invested and in dead band: stays exactly at w0
    w0 = np.array([0.3, 0.3, 0.2, 0.1, 0.1])
    f = K_ * w0 + 0.0009 + 0.002
    w = solve_target(f, w0)
    assert np.max(np.abs(w - w0)) < 1e-12
    assert not is_hold(w0 + np.array([2e-12, 0, 0, 0, 0]), w0)
