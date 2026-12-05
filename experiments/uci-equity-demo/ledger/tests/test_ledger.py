import itertools
from fractions import Fraction as F

import numpy as np
import pytest

from uci_ledger.ledger import (Account, LedgerError, max_drawdown, solve_post_cost_value,
                               solve_post_cost_value_bisect, validate_weights)

K = 0.001  # 10 bp per side (fabricated tests only; official value comes from the protocol)


def exact_root_by_sign_enumeration(V, w, old, k):
    """Independent rational solver: try every sign pattern, keep the consistent one."""
    V, k = F(V), F(k)
    w = [F(x) for x in w]
    old = [F(x) for x in old]
    found = set()
    for sig in itertools.product((-1, 1), repeat=len(w)):
        num = V + k * sum(s * o for s, o in zip(sig, old))
        den = 1 + k * sum(s * x for s, x in zip(sig, w))
        v = num / den
        if all(s * (x * v - o) >= 0 for s, x, o in zip(sig, w, old)):
            found.add(v)
    assert len(found) == 1, found
    return found.pop()


def test_all_cash_to_full_investment_hand_value():
    a = Account(2, 10_000.0)
    f = a.fill_target([0.5, 0.5], np.array([20.0, 50.0]), K)
    assert f.post_value == pytest.approx(10_000.0 / 1.001, rel=1e-15)
    assert f.fee == pytest.approx(10_000.0 - 10_000.0 / 1.001, rel=1e-12)
    assert a.shares == pytest.approx([10_000 / 1.001 / 2 / 20, 10_000 / 1.001 / 2 / 50])
    assert a.cash == 0.0


def test_partial_investment_cash_residual():
    a = Account(3, 10_000.0)
    f = a.fill_target([0.2, 0.3, 0.0], np.array([10.0, 10.0, 10.0]), K)
    v = 10_000.0 / (1 + 0.5 * K)
    assert f.post_value == pytest.approx(v, rel=1e-15)
    assert a.cash == pytest.approx(0.5 * v, rel=1e-15)
    assert f.fee == pytest.approx(K * 0.5 * v, rel=1e-12)


def test_full_liquidation():
    a = Account(2, 1000.0)
    a.shares = np.array([10.0, 5.0])
    a.cash = 100.0
    o = np.array([30.0, 40.0])
    f = a.fill_target([0.0, 0.0], o, K)
    V = 100 + 300 + 200
    assert f.post_value == pytest.approx(V - K * 500, rel=1e-15)
    assert a.cash == pytest.approx(V - K * 500, rel=1e-15)
    assert np.all(a.shares == 0)


def test_target_equal_to_current_is_free():
    a = Account(2, 1000.0)
    a.shares = np.array([10.0, 5.0])
    a.cash = 500.0
    o = np.array([30.0, 40.0])
    V = 500 + 300 + 200
    f = a.fill_target([300 / V, 200 / V], o, K)
    assert f.fee == pytest.approx(0.0, abs=1e-12)
    assert a.shares == pytest.approx([10.0, 5.0], rel=1e-14)


def test_mixed_buy_sell_against_rational_solver():
    rng = np.random.default_rng(123)
    for trial in range(400):
        n = int(rng.integers(1, 6))
        # rational-friendly inputs: cents and weights on a 1/1000 grid
        old = [int(x) / 100 for x in rng.integers(0, 500_000, n)]
        cash = int(rng.integers(0, 500_000)) / 100
        if cash + sum(old) <= 0:
            cash = 1.0
        raw = rng.integers(0, 1000, n)
        if rng.random() < 0.3:
            raw[rng.integers(0, n)] = 0
        scale = rng.choice([0.0, 0.5, 1.0])
        w = [int(x) / 1000 for x in (raw / max(raw.sum(), 1) * 1000 * scale).astype(int)]
        k = [0.0, 0.001, 0.01, 0.2][trial % 4]
        V = cash + sum(old)
        exact = exact_root_by_sign_enumeration(F(cash) + sum(F(o) for o in old), w, old, k)
        v = solve_post_cost_value(V, np.array(w), np.array(old), k)
        vb = solve_post_cost_value_bisect(V, np.array(w), np.array(old), k)
        assert v == pytest.approx(float(exact), rel=1e-12, abs=1e-9)
        assert vb == pytest.approx(float(exact), rel=1e-11, abs=1e-8)
        # ledger identities through Account
        a = Account(n, 1.0)
        prices = rng.uniform(1.0, 100.0, n)
        a.shares = np.array(old) / prices
        a.cash = cash
        f = a.fill_target(np.array(w), prices, k)
        assert f.fee == pytest.approx(V - f.post_value, rel=1e-9, abs=1e-9)
        assert a.cash >= 0 and np.all(a.shares >= 0)
        assert a.value(prices) == pytest.approx(f.post_value, rel=1e-12)
        assert a.shares * prices == pytest.approx(np.array(w) * f.post_value, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("w", [[-0.1, 0.5], [0.6, 0.6], [np.nan, 0.1], [0.5], [0.3, 0.3, 0.3]])
def test_invalid_weights(w):
    with pytest.raises(LedgerError):
        validate_weights(w, 2)


def test_rounding_repair_only_within_tolerance():
    w = validate_weights([0.5, 0.5 + 5e-13], 2)
    assert w.sum() <= 1.0
    with pytest.raises(LedgerError):
        validate_weights([0.5, 0.5 + 1e-9], 2)


def test_zero_fee_keeps_value():
    a = Account(2, 1000.0)
    f = a.fill_target([0.25, 0.75], np.array([3.0, 7.0]), 0.0)
    assert f.post_value == 1000.0 and f.fee == 0.0


def test_bad_prices_and_fee():
    a = Account(2, 1000.0)
    with pytest.raises(LedgerError):
        a.fill_target([0.5, 0.5], np.array([0.0, 1.0]), K)
    with pytest.raises(LedgerError):
        solve_post_cost_value(100.0, np.array([1.0]), np.array([0.0]), 1.0)
    with pytest.raises(LedgerError):
        Account(2, 0.0)


def test_max_drawdown_hand():
    assert max_drawdown([100, 110, 99, 120, 90]) == pytest.approx(0.25)
    assert max_drawdown([100, 100, 100]) == 0.0
    assert max_drawdown([100, 101, 102]) == 0.0
    assert max_drawdown([100, 80]) == pytest.approx(0.2)
