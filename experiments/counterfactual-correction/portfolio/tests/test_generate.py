import math

import numpy as np

from tb import config as K
from tb.generate import draw_primitives, hidden_state, body_returns, prices, eval_markets, fit_or_cal_market


def test_draw_order_and_shapes():
    p = draw_primitives(12, 4)
    rng = np.random.Generator(np.random.PCG64(12))
    s = (4, 72, 5)
    gap = rng.uniform(-0.0015, 0.0015, s)
    hd = 2 * rng.integers(0, 2, s) - 1
    keep = rng.random(s)
    zc = rng.uniform(-math.sqrt(3), math.sqrt(3), (4, 72))
    zi = rng.uniform(-math.sqrt(3), math.sqrt(3), s)
    for k, v in dict(gap=gap, hdraw=hd, keep=keep, zc=zc, zi=zi).items():
        assert np.array_equal(p[k], v), k
    assert set(np.unique(p["hdraw"])) == {-1, 1}
    assert np.all(np.abs(p["gap"]) <= 0.0015) and np.all(np.abs(p["zi"]) <= math.sqrt(3))


def test_hidden_state_laws():
    hd = np.array([[[1], [-1], [-1], [1], [1]]])
    keep = np.array([[[0.0], [0.5], [0.9], [0.79], [0.80]]])
    hP = hidden_state(hd, keep, np.array([True]))
    hF = hidden_state(hd, keep, np.array([False]))
    assert hF[0, :, 0].tolist() == [1, -1, -1, 1, 1]
    # t1 keep .5<.8 -> stay 1; t2 .9 -> hdraw -1; t3 .79 -> stay -1; t4 .80 -> hdraw 1
    assert hP[0, :, 0].tolist() == [1, 1, -1, -1, 1]


def test_body_formula_and_prices():
    p = draw_primitives(13, 2)
    h = hidden_state(p["hdraw"], p["keep"], np.array([True, False]))
    b = body_returns(p["gap"], h, p["zc"], p["zi"])
    e, t, i = 1, 5, 3
    want = (0.0004 + 0.0012 * np.sign(p["gap"][e, t - 1, i]) + 0.0035 * h[e, t, i]
            + 0.002 * p["zc"][e, t] + 0.004 * p["zi"][e, t, i])
    assert b[e, t, i] == want
    want0 = 0.0004 + 0.0035 * h[e, 0, i] + 0.002 * p["zc"][e, 0] + 0.004 * p["zi"][e, 0, i]
    assert abs(b[e, 0, i] - want0) < 1e-18          # sign before t=0 is 0
    O, C = prices(p["gap"], b)
    assert O[e, 0, i] == 100.0 * (1 + p["gap"][e, 0, i])
    assert C[e, t, i] == O[e, t, i] * (1 + b[e, t, i])
    assert O[e, t, i] == C[e, t - 1, i] * (1 + p["gap"][e, t, i])


def test_eval_forks_share_primitives():
    prims, m = eval_markets(14, 3)
    assert np.array_equal(m["F"]["h"], prims["hdraw"])
    assert np.array_equal(m["P"]["h"][:, 0], prims["hdraw"][:, 0])
    assert np.array_equal(m["P"]["O"][:, 0], m["F"]["O"][:, 0])   # day-0 open identical
    lagP = np.mean(m["P"]["h"][:, 1:] == m["P"]["h"][:, :-1])
    assert lagP > 0.8


def test_fit_market_split():
    prims, pers, m = fit_or_cal_market(101, 6, 3)
    assert pers.tolist() == [True] * 3 + [False] * 3
    assert np.array_equal(m["h"][3:], prims["hdraw"][3:])
