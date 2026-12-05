"""Ledger tests on invented books/prices (fixture seed 12)."""

from decimal import Decimal, localcontext

import numpy as np

from adaptmkt import ledger, ledger_ref

C = 0.001


def _rand_case(rng, B):
    shares = rng.uniform(0, 30, size=(B, 5)) * (rng.uniform(size=(B, 5)) < 0.7)
    cash = rng.uniform(0, 5000, size=B)
    opens = rng.uniform(50, 150, size=(B, 5))
    keep = np.where(rng.uniform(size=B) < 0.2, 0.0, rng.uniform(size=B))
    keep[:3] = [1.0, 0.0, 0.5]
    raw = rng.uniform(size=(B, 6)) * (rng.uniform(size=(B, 6)) < 0.6)
    raw[:, 0] += 1e-3
    raw /= raw.sum(axis=1, keepdims=True)
    return shares, cash, opens, keep, raw[:, 0], raw[:, 1:]


def test_hold_is_exact_noop():
    sh = np.array([[1.0, 2, 0, 0, 3]])
    f = ledger.fill(sh, np.array([100.0]), np.full((1, 5), 90.0), np.array([1.0]), np.array([0.3]),
                    np.array([[0.7, 0, 0, 0, 0]]))
    assert f["shares_after"].tobytes() == sh.tobytes()
    assert f["fee"][0] == 0 and f["cash_after"][0] == 100.0


def test_buy_from_cash_fee_and_selffinance():
    f = ledger.fill(np.zeros((1, 5)), np.array([10000.0]), np.full((1, 5), 100.0), np.array([0.0]),
                    np.array([0.0]), np.full((1, 5), 0.2))
    Y = 10000 / (1 + C)
    assert abs(f["Y"][0] - Y) < 1e-9
    assert abs(f["fee"][0] - C * Y) < 1e-9
    assert abs(f["nav_open_post"][0] + f["fee"][0] - 10000) < 1e-9
    assert abs(f["cash_after"][0]) < 1e-9


def test_full_liquidation():
    sh = np.array([[10.0, 10, 10, 10, 10]])
    f = ledger.fill(sh, np.array([0.0]), np.full((1, 5), 100.0), np.array([0.0]), np.array([1.0]),
                    np.zeros((1, 5)))
    assert np.all(f["shares_after"] == 0)
    assert abs(f["cash_after"][0] - 5000 * (1 - C)) < 1e-9


def test_partial_keep_in_kind():
    sh = np.array([[10.0, 0, 0, 0, 0]])
    f = ledger.fill(sh, np.array([1000.0]), np.full((1, 5), 100.0), np.array([0.5]), np.array([0.0]),
                    np.array([[0, 1.0, 0, 0, 0]]))
    # keeps 5 shares of stock0 and $500 cash; sells 5 shares and buys stock1 with the 1000 pool
    assert abs(f["shares_after"][0, 0] - 5.0) < 1e-12
    assert f["cash_after"][0] >= 500 - 1e-9
    assert abs(f["nav_open_post"][0] + f["fee"][0] - 2000) < 1e-9


def test_vectorized_matches_decimal_reference_random():
    rng = np.random.Generator(np.random.PCG64(12))
    B = 400
    sh, cash, opens, keep, wc, w = _rand_case(rng, B)
    f = ledger.fill(sh, cash, opens, keep, wc, w)
    assert np.all(f["cash_after"] >= -1e-7)
    assert np.abs(f["selffinance_residual"]).max() < 1e-8
    assert np.abs(f["identity_residual"]).max() < 1e-8
    with localcontext() as ctx:
        ctx.prec = 50
        for b in range(B):
            H = [Decimal(float(s)) * Decimal(float(o)) for s, o in zip(sh[b], opens[b])]
            Y = ledger_ref._root(H, Decimal(float(cash[b])), Decimal(float(keep[b])),
                                 [Decimal(float(x)) for x in w[b]], ledger_ref.FEE)
            assert abs(float(Y) - f["Y"][b]) < 1e-8 * max(1.0, float(Y))


def test_replay_matches_vectorized_path():
    rng = np.random.Generator(np.random.PCG64(13))
    T, k0 = 20, 5
    opn = rng.uniform(80, 120, size=(T, 5))
    close = rng.uniform(80, 120, size=(T, 5))
    acts = []
    sh, cash = np.zeros((1, 5)), np.array([10000.0])
    marks = []
    for k in range(k0, T):
        _, _, _, keep, wc, w = _rand_case(rng, 4)
        a = (keep[3], wc[3], w[3])
        acts.append(a)
        f = ledger.fill(sh, cash, opn[k][None], np.array([a[0]]), np.array([a[1]]), a[2][None])
        sh, cash = f["shares_after"], f["cash_after"]
        marks.append((f["nav_open_pre"][0], f["nav_open_post"][0], (sh[0] * close[k]).sum() + cash[0], f["fee"][0]))
    ref = ledger_ref.replay_account(opn, close, acts, k0)
    for got, exp in zip(marks, ref):
        for g, e in zip(got, exp):
            assert abs(g - float(e)) < 1e-8


def test_announced_equity_formula():
    sh = np.array([[10.0, 0, 0, 0, 0]])
    cash = np.array([1000.0])
    close_prev = np.full((1, 5), 100.0)
    ae, cw, nav = ledger.announced_equity(sh, cash, close_prev, np.array([0.5]), np.array([0.2]))
    assert nav[0] == 2000 and cw[0] == 0.5
    assert abs(ae[0] - (1 - 0.5 * 0.5 - 0.5 * 0.2)) < 1e-15
