"""Guards: causality, cross-book isolation, permutation equivariance, rejections, determinism."""

import json
import math
from decimal import Decimal

import numpy as np
import pytest

from laeval import (HOLD, ActionError, CashBook, ConstantTarget, EqualWeightBuyAndHold,
                    PanelError, SyntheticPanel, invented_panel, parse_action, run_book, run_books)
from laeval.cli import main as cli_main

TOL = Decimal("1e-40")


def data_hungry(ctx):
    """Deterministic, permutation-equivariant policy that depends on every visible number."""
    s = float(ctx.opens.sum() + ctx.closes.sum() + ctx.cash + ctx.shares.sum())
    keep = (s * 997.0) % 1.0
    keep = 0.0 if keep < 0.3 else (1.0 if keep > 0.85 else keep)
    mom = ctx.closes[-1] / ctx.closes[0]
    raw = np.maximum(mom - np.median(mom), 0.0) + 1e-3 * ctx.weights_prev_close[1:]
    w_cash = 0.25
    w = (1 - w_cash) * raw / raw.sum() if raw.sum() > 0 else np.zeros_like(raw)
    if raw.sum() <= 0:
        w_cash = 1.0
    return (keep, w_cash, w.tolist())


# ---------------- causality / no unseen data ----------------

def test_context_is_causal_and_read_only():
    p = invented_panel(2, 3, 6, with_labels=True)
    seen = []

    def spy(ctx):
        k = ctx.decision_index
        assert ctx.opens.shape == (k, 3) and ctx.closes.shape == (k, 3)
        assert np.allclose(ctx.closes[-1], [float(x) for x in p.close_dec(k - 1)])
        assert ctx.labels == p.labels[:k]
        with pytest.raises(ValueError):
            ctx.opens[0, 0] = 1.0
        with pytest.raises(ValueError):
            ctx.shares[0] = 1.0
        assert not hasattr(ctx, "panel")
        seen.append(k)
        return HOLD

    run_book(p, spy)
    assert seen == [1, 2, 3, 4, 5, 6]


def _perturb_from(p: SyntheticPanel, m: int, factor: str) -> SyntheticPanel:
    """Copy of p with opens/closes of sessions >= m scaled (session m open included)."""
    j = p.to_json()
    for t in range(m, len(j["opens"])):
        j["opens"][t] = [str(Decimal(x) * Decimal(factor)) for x in j["opens"][t]]
        j["closes"][t] = [str(Decimal(x) * Decimal(factor) * Decimal("1.01") ** t) for x in j["closes"][t]]
    j["provenance"] += " [perturbed]"
    return SyntheticPanel.from_json(j)


@pytest.mark.parametrize("m", [1, 3, 7])
def test_future_perturbation_cannot_change_past_or_current_decision(m):
    a = invented_panel(4, 5, 10, gap_sd=0.03, body_sd=0.03)
    b = _perturb_from(a, m, "1.37")
    ra, rb = run_book(a, data_hungry), run_book(b, data_hungry)
    for k in range(1, m + 1):  # decision k sees sessions 0..k-1 < m only
        assert ra["trace"][k - 1]["action"] == rb["trace"][k - 1]["action"], k
    # sanity: the perturbation is visible to some later decision
    assert any(ra["trace"][k]["action"] != rb["trace"][k]["action"] for k in range(m, 10))


# ---------------- isolation ----------------

def test_cross_book_isolation():
    p = invented_panel(8, 4, 12)
    alone = run_book(p, EqualWeightBuyAndHold(), "EW")
    views = []

    def spy(ctx):
        views.append((ctx.decision_index, ctx.cash, ctx.shares.copy()))
        return data_hungry(ctx)

    rep = run_books(p, [("X", spy), ("EW", EqualWeightBuyAndHold()), ("CASH", CashBook())])
    assert [b["name"] for b in rep["books"]] == ["X", "EW", "CASH"]  # input order, no ranking
    assert rep["config"]["ranking"] is None
    assert json.dumps(rep["books"][1]) == json.dumps(alone)
    x = rep["books"][0]
    for (k, cash, shares), t in zip(views[1:], x["trace"][:-1]):
        assert math.isclose(cash, float(t["cash_after_fill"]), rel_tol=1e-12, abs_tol=1e-9)
    assert rep["books"][2]["summary"]["ending_usd"] == "10000"


def test_shared_stateful_policy_rejected():
    ew = EqualWeightBuyAndHold()
    with pytest.raises(ValueError):
        run_books(invented_panel(1, 2, 3), [("A", ew), ("B", ew)])
    with pytest.raises(ValueError):
        run_books(invented_panel(1, 2, 3), [("A", CashBook()), ("A", CashBook())])


# ---------------- permutations ----------------

@pytest.mark.parametrize("order", [[2, 0, 3, 1], [3, 2, 1, 0]])
def test_permutation_equivariance(order):
    p = invented_panel(21, 4, 9, gap_sd=0.02)
    q = p.permuted(order)
    for pol in (EqualWeightBuyAndHold, lambda: data_hungry):
        ra, rq = run_book(p, pol()), run_book(q, pol())
        for key in ("ending_usd", "total_fees_usd", "traded_notional_usd",
                    "max_decline_from_initial_usd"):
            assert abs(Decimal(ra["summary"][key]) - Decimal(rq["summary"][key])) <= Decimal("1e-30")
        for name in p.stocks:
            assert abs(Decimal(ra["summary"]["final_shares"][name])
                       - Decimal(rq["summary"]["final_shares"][name])) <= Decimal("1e-30")


# ---------------- rejections ----------------

def _good():
    return dict(scope="synthetic-only", provenance="test", stocks=["SYN00", "SYN01"],
                opens=[[1, 2], [1, 2]], closes=[[1, 2], [1, 2]], labels=None, events=[])


@pytest.mark.parametrize("patch", [
    {"scope": "market"}, {"scope": "SYNTHETIC-ONLY"}, {"provenance": ""},
    {"stocks": ["AAPL", "SYN01"]}, {"stocks": ["SYN00", "SYN00"]},
    {"opens": [[1, 2], [None, 2]]}, {"opens": [[1, 2], [float("nan"), 2]]},
    {"closes": [[1, 2], [1, float("inf")]]}, {"closes": [[1, 2], [1, 0]]},
    {"closes": [[1, 2], [1, -3]]}, {"closes": [[1, 2], [1]]}, {"opens": [[1, 2]], "closes": [[1, 2]]},
    {"events": [{"session": 1, "stock": "SYN00", "kind": "dividend", "amount": "0.1"}]},
    {"events": [{"session": 1, "stock": "SYN01", "kind": "delisting"}]},
    {"events": None}, {"labels": ["2001-01-02", "2001-01-01"]}, {"labels": ["t0", "t1"]},
    {"closes": [[1, 2], [1, "n/a"]]}, {"closes": [[1, 2], [1, True]]},
])
def test_panel_rejections(patch):
    kw = _good()
    kw.update(patch)
    with pytest.raises(PanelError):
        SyntheticPanel(**kw)


def test_panel_json_requires_explicit_fields():
    j = SyntheticPanel(**_good()).to_json()
    for key in ("scope", "events", "provenance"):
        bad = dict(j)
        del bad[key]
        with pytest.raises(PanelError):
            SyntheticPanel.from_json(bad)
    with pytest.raises(PanelError):
        SyntheticPanel.from_json({**j, "fundamentals": {}})


def test_factor_panel_rejects_bad_factors():
    base = dict(scope="synthetic-only", provenance="t", stocks=["SYN00"], base_open=[10],
                base_close=[10])
    SyntheticPanel.from_factors(**base, gap=[[1.01]], body=[[0.99]])
    for g, b in ([[0]], [[1]]), ([[1]], [[-1]]), ([[float("nan")]], [[1]]), ([[None]], [[1]]):
        with pytest.raises(PanelError):
            SyntheticPanel.from_factors(**base, gap=g, body=b)


S3 = ["SYN00", "SYN01", "SYN02"]


@pytest.mark.parametrize("raw", [
    "BUY", "hold", None, 3, (1.5, 1, [0, 0, 0]), (-0.1, 1, [0, 0, 0]),
    (0, 1.1, [-0.1, 0, 0]), (0, 0.5, [0.2, 0.2, 0.2]), (0, 0, [1, 0]),
    (0, 0, [float("nan"), 1, 0]), (0, 0, {"SYN09": 1.0}), {"keep": 0, "w_cash": 1},
    {"keep": 0, "w_cash": 1, "w_stocks": [0, 0, 0], "leverage": 2}, (0, 0, "SYN00"),
    (0, 0, [float("inf"), 0, 0]),
])
def test_action_rejections(raw):
    with pytest.raises(ActionError):
        parse_action(raw, S3)


def test_unsupported_action_aborts_run():
    with pytest.raises(ActionError):
        run_book(invented_panel(1, 3, 3), lambda ctx: (0, 0, [0.5, 0.6, -0.1]))


def test_runner_rejects_non_panel_input():
    with pytest.raises(TypeError):
        run_book({"scope": "synthetic-only"}, CashBook())


# ---------------- determinism / CLI ----------------

def test_deterministic_repeat(tmp_path):
    p = invented_panel(9, 4, 10)
    a = json.dumps(run_books(p, [("X", data_hungry), ("EW", EqualWeightBuyAndHold())]))
    b = json.dumps(run_books(p, [("X", data_hungry), ("EW", EqualWeightBuyAndHold())]))
    assert a == b
    out = tmp_path / "r.json"
    assert cli_main(["--seed", "2", "--stocks", "3", "--decisions", "4", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["scope"] == "synthetic-only" and "SYNTHETIC" in rep["banner"]
    assert [b["name"] for b in rep["books"]] == ["CASH", "EW_BUY_HOLD"]


def test_cli_rejects_non_synthetic_panel_file(tmp_path):
    j = SyntheticPanel(**_good()).to_json()
    j["scope"] = "historical"
    f = tmp_path / "p.json"
    f.write_text(json.dumps(j))
    with pytest.raises(PanelError):
        cli_main(["--panel", str(f)])


def test_constant_target_with_float32_like_weights_runs():
    p = invented_panel(3, 3, 5)
    r = run_book(p, ConstantTarget(np.float32(0.1), np.array([0.3, 0.3, 0.3], dtype=np.float32)))
    assert r["summary"]["n_decisions_with_trades"] >= 1
