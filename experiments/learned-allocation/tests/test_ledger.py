from fractions import Fraction

import torch

from learned_allocation.ledger import execute_at_open, ledger_step
from learned_allocation.ledger_reference import exact_fill

T = lambda *x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
C = 0.001


def act(keep, cash, *stocks):
    return T(keep, cash, *stocks).unsqueeze(0)


def test_all_cash_to_single_stock_fixture():
    f = execute_at_open(T(10_000.0), T(0.0, 0.0).unsqueeze(0), act(0, 0, 1, 0), C)
    y = 10_000 / 1.001
    assert abs(float(f.values[0, 0]) - y) < 1e-9
    assert float(f.values[0, 1]) == 0.0
    assert float(f.cash[0]) == 0.0  # exactly 100% invested
    assert abs(float(f.fee[0]) - 0.001 * y) < 1e-12
    assert abs(float(f.cash[0] + f.values.sum()) - (10_000 - float(f.fee[0]))) < 1e-9


def test_all_stock_to_cash_fixture():
    f = execute_at_open(T(0.0), T(6000.0, 4000.0).unsqueeze(0), act(0, 1, 0, 0), C)
    assert f.values.tolist() == [[0.0, 0.0]]  # exactly 0% stock
    assert abs(float(f.cash[0]) - 9990.0) < 1e-9
    assert abs(float(f.fee[0]) - 10.0) < 1e-9


def test_hold_is_exact_after_gap():
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        cash = torch.rand(1, generator=g, dtype=torch.float64) * 5000
        vals = torch.rand(1, 4, generator=g, dtype=torch.float64) * 3000
        gap = torch.randn(1, 4, generator=g, dtype=torch.float64) * 0.05
        body = torch.randn(1, 4, generator=g, dtype=torch.float64) * 0.05
        r = ledger_step(cash, vals, act(1, 0, 0, 0, 0, 0), gap, body, C)
        v_open = vals * torch.exp(gap)
        assert torch.equal(r.fill.values, v_open)  # bitwise: no trade after the gap
        assert torch.equal(r.fill.cash, cash)  # zero interest, no fee
        assert float(r.fill.fee[0]) == 0.0
        assert torch.equal(r.fill.traded, torch.zeros_like(v_open))


def test_fee_is_rate_times_actual_traded_and_self_financing():
    g = torch.Generator().manual_seed(2)
    for _ in range(200):
        n = 5
        cash = torch.rand(1, generator=g, dtype=torch.float64) * 10_000
        vals = torch.rand(1, n, generator=g, dtype=torch.float64) * 4000 * (torch.rand(1, n, generator=g) > 0.3)
        a = torch.distributions.Dirichlet(torch.full((n + 2,), 0.7, dtype=torch.float64)).sample()
        f = execute_at_open(cash, vals, a.unsqueeze(0), C)
        traded = f.values - vals
        assert torch.allclose(f.traded, traded)
        assert abs(float(f.fee) - C * float(traded.abs().sum())) < 1e-12
        V = float(cash + vals.sum())
        assert abs(float(f.cash + f.values.sum()) - (V - float(f.fee))) < 1e-8
        assert abs(float(f.cash) - (float(cash) - float(traded.sum()) - float(f.fee))) < 1e-8
        assert float(f.cash) >= 0 and (f.values >= 0).all()


def test_matches_exact_rational_reference():
    g = torch.Generator().manual_seed(3)
    for _ in range(300):
        n = 4
        cash = torch.rand(1, generator=g, dtype=torch.float64) * 8000
        vals = torch.rand(1, n, generator=g, dtype=torch.float64) * 5000
        a = torch.distributions.Dirichlet(torch.full((n + 2,), 0.5, dtype=torch.float64)).sample()
        a = a / a.sum()
        fq = [Fraction(float(x)) for x in a]
        fq[1] = 1 - fq[0] - sum(fq[2:])  # make exactly simplex in rationals
        a = torch.tensor([float(x) for x in fq], dtype=torch.float64)
        f = execute_at_open(cash, vals, a.unsqueeze(0), C)
        ref = exact_fill(Fraction(float(cash)), [Fraction(float(v)) for v in vals[0]], fq[0], fq[1], fq[2:], Fraction(1, 1000))
        assert abs(float(f.cash) - float(ref["cash"])) < 1e-7
        assert abs(float(f.fee) - float(ref["fee"])) < 1e-9
        for i in range(n):
            assert abs(float(f.values[0, i]) - float(ref["values"][i])) < 1e-7


def test_partial_keep_fixture_against_reference():
    # keep half, reallocate the other half fully into stock 2.
    f = execute_at_open(T(2000.0), T(6000.0, 2000.0).unsqueeze(0), act(0.5, 0, 0, 0.5), C)
    ref = exact_fill(Fraction(2000), [Fraction(6000), Fraction(2000)], Fraction(1, 2), Fraction(0), [Fraction(0), Fraction(1, 2)], Fraction(1, 1000))
    # stock 1: keeps 3000 (sold 3000); stock 2: 1000 kept + y/2; cash: 1000 kept.
    assert abs(float(f.values[0, 0]) - 3000.0) < 1e-9
    assert abs(float(f.cash[0]) - 1000.0) < 1e-9
    assert abs(float(f.values[0, 1]) - float(ref["values"][1])) < 1e-9
    # 0.5*y + 0.001*(3000 + (y/2 - 1000)) = 0.5*10000  =>  y = 4998 / 0.5005
    y = 4998 / 0.5005
    assert abs(float(f.values[0, 1]) - (1000 + y / 2)) < 1e-9
    assert abs(float(ref["y"]) - y) < 1e-9


def test_dollar_ledger_equals_share_ledger():
    open_ = T(50.0, 20.0)
    close_prev = T(48.0, 21.0)
    close = T(51.0, 19.5)
    shares = T(10.0, 30.0)
    cash = T(1000.0)
    vals_prev = (shares * close_prev).unsqueeze(0)
    gap = torch.log(open_ / close_prev).unsqueeze(0)
    body = torch.log(close / open_).unsqueeze(0)
    r = ledger_step(cash, vals_prev, act(0.2, 0.3, 0.1, 0.4), gap, body, C)
    new_shares = r.fill.values[0] / open_
    assert torch.allclose(r.values[0], new_shares * close, atol=1e-10)
    traded_notional = ((new_shares - shares).abs() * open_).sum()
    assert abs(float(r.fill.fee) - C * float(traded_notional)) < 1e-10


def test_gradcheck_ledger_away_from_kinks():
    cash = T(3000.0).requires_grad_()
    vals = T(2000.0, 1500.0, 500.0).unsqueeze(0).requires_grad_()
    a = T(0.2, 0.1, 0.05, 0.25, 0.4).unsqueeze(0).requires_grad_()

    def f(cash, vals, a):
        r = execute_at_open(cash, vals, a, C)
        return r.cash + r.values.sum(-1), r.values

    assert torch.autograd.gradcheck(f, (cash, vals, a))
