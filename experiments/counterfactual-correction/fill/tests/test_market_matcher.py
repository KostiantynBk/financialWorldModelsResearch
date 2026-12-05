"""Invented fixtures only: exhaustive design grid, extreme depths, draw order on an unrelated seed."""
import itertools

import numpy as np
import pytest

from resid_a.market import check_design_invariants, depths, draw_eval, draw_train, fill
from resid_a.matcher import match_ioc_buy, two_level_fill

GRID = list(itertools.product((-1, 0, 1), range(-12, 13), range(-12, 13), (0.1, 0.9)))


def _grid_arrays():
    g = np.array(GRID, dtype=object)
    return (g[:, 0].astype(int), g[:, 1].astype(int), g[:, 2].astype(int), g[:, 3].astype(float))


@pytest.mark.parametrize("shared", [True, False])
def test_invariants_whole_support(shared):
    x, U, V, H = _grid_arrays()
    L, T = depths(x, U, V, H, shared)
    check_design_invariants(L, T)
    assert (T - L).min() >= 6 and T.max() <= 100 and L.min() == 18 and T.max() == 82


def test_identical_conditional_share_marginals_across_laws():
    # weight H=0.1 by .75 and H=0.9 by .25 to represent H~U[0,1) exactly for the W choice
    x, U, V, H = _grid_arrays()
    w = np.where(H < 0.5, 0.75, 0.25)
    for shared in (True, False):
        L, T = depths(x, U, V, H, shared)
        for xv in (-1, 0, 1):
            m = x == xv
            for arr, lo in ((T, 53 + 5 * xv), (L, 23 + 5 * xv)):
                vals = np.arange(lo, lo + 25)
                pmf = np.array([w[m & (arr == v)].sum() for v in vals]) / w[m].sum()
                assert np.allclose(pmf, 1 / 25, atol=1e-12)


def test_shared_law_mechanics():
    L, T = depths(0, 5, -7, 0.74, True)
    assert (L, T) == (40, 70)  # W=U
    L, T = depths(0, 5, -7, 0.75, True)
    assert (L, T) == (40, 58)  # H>=.75 -> W=V
    L, T = depths(0, 5, -7, 0.10, False)
    assert (L, T) == (40, 58)  # independent -> W=V


@pytest.mark.parametrize("x,U,W,L,T", [
    (1, 12, 12, 52, 82),     # deepest book
    (-1, -12, -12, 18, 48),  # thinnest book
    (1, 12, -12, 52, 58),    # minimum 50.01 depth (6 shares)
    (-1, -12, 12, 18, 72),   # maximum 50.01 depth (54 shares)
])
def test_known_extreme_depths(x, U, W, L, T):
    L_, T_ = depths(x, U, W, 0.5, False)  # independent: W=V
    assert (int(L_), int(T_)) == (L, T)
    q, p = fill(False, L_, T_)
    assert q == L and p == pytest.approx(50.0 * L, abs=0)
    q, p = fill(True, L_, T_)
    assert q == T and abs(p - (50 * L + 50.01 * (T - L))) < 1e-9
    hq, hc = two_level_fill(L, T, True)
    assert hq == T and hc == 5000 * L + 5001 * (T - L)


def test_formula_equals_independent_matcher_on_whole_support():
    x, U, V, H = _grid_arrays()
    for shared in (True, False):
        L, T = depths(x, U, V, H, shared)
        for high in (False, True):
            q, p = fill(np.full(L.shape, high), L, T)
            for i in range(0, len(L), 7):
                fq, fc = two_level_fill(int(L[i]), int(T[i]), high)
                assert fq == q[i] and abs(fc / 100 - p[i]) < 1e-9


def test_matcher_generic_behaviour():
    assert match_ioc_buy([(5001, 10), (5000, 30)], 5001, 100) == (40, 30 * 5000 + 10 * 5001)
    assert match_ioc_buy([(5000, 120)], 5001, 100) == (100, 500000)  # order size cap
    assert match_ioc_buy([(5001, 10)], 5000, 100) == (0, 0)


def test_draw_order_unrelated_seed():
    s = 11  # unrelated fixture seed
    d = draw_train(np.random.Generator(np.random.PCG64(s)), 5)
    r = np.random.Generator(np.random.PCG64(s))
    exp = [r.integers(-1, 2, 5), r.integers(-12, 13, 5), r.integers(-12, 13, 5), r.random(5),
           r.integers(0, 2, 5), r.integers(0, 2, 5)]
    for k, e in zip(("x", "U", "V", "H", "regime", "bid"), exp):
        assert np.array_equal(d[k], e)
    d = draw_eval(np.random.Generator(np.random.PCG64(s)), 5)
    r = np.random.Generator(np.random.PCG64(s))
    exp = [r.integers(-1, 2, 5), r.integers(-12, 13, 5), r.integers(-12, 13, 5), r.random(5)]
    for k, e in zip(("x", "U", "V", "H"), exp):
        assert np.array_equal(d[k], e)
    assert set(d) == {"x", "U", "V", "H"}
