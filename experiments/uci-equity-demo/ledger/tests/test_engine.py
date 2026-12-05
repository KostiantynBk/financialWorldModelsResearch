import datetime as dt
import itertools
import json
from fractions import Fraction as F

import numpy as np
import pytest

from conftest import FULL_DATES, HEADER, weekly_dates
from uci_ledger.baselines import (cash_policy, ewh_policy, make_momentum_policy,
                                  momentum_selection)
from uci_ledger.data import panel_from_rows
from uci_ledger.engine import HOLD, PolicyError, run_policy
from uci_ledger.orders import (OrderFileError, decisions_equal, dump_orders, load_orders,
                               order_file_policy, orders_from_run, perturbation_audit,
                               replay_audit, validate_orders)
from uci_ledger.report import write_run

K = 0.001
CASH0 = 10_000.0
Q2_FIRST = 12  # fabricated panel: weeks 0..11 are 2099Q1


def run(panel, policy, first=Q2_FIRST, name="x", k=K):
    return run_policy(panel, policy, first_fill=first, initial_cash=CASH0, fee_rate=k,
                      name=name, label="test")


# ---------------------------------------------------------------- baselines / marks
def test_cash_baseline(full_panel):
    r = run(full_panel, cash_policy)
    s = r.summary
    assert s["final_value"] == CASH0 and s["max_drawdown"] == 0.0 and s["total_fees"] == 0.0
    assert r.fills == [] and s["n_weeks"] == 13 and s["n_marks"] == 1 + 3 * 13
    assert r.marks[0]["kind"] == "initial" and r.marks[0]["date"] == FULL_DATES[11].isoformat()


def test_ewh_matches_hand_formula(full_panel):
    r = run(full_panel, ewh_policy)
    n = len(full_panel.symbols)
    o = np.asarray(full_panel.opens[Q2_FIRST])
    shares = (CASH0 / (1 + K) / n) / o
    expected_final = float((shares * full_panel.closes[-1]).sum())
    assert r.summary["final_value"] == pytest.approx(expected_final, rel=1e-13)
    assert r.summary["total_fees"] == pytest.approx(CASH0 - CASH0 / (1 + K), rel=1e-12)
    assert [d.action for d in r.decisions] == ["TARGET"] + [HOLD] * 12
    assert {f["week_index"] for f in r.fills} == {Q2_FIRST}  # HOLD never rebalances
    # marks alternate open_pre/open_post/close and HOLD weeks have pre == post
    for m_pre, m_post in zip(r.marks[1::3], r.marks[2::3]):
        assert m_pre["kind"] == "open_pre" and m_post["kind"] == "open_post"
        if m_pre["week_index"] != Q2_FIRST:
            assert m_pre["value"] == m_post["value"]


def test_drawdown_counts_fee_mark():
    dates = weekly_dates(dt.date(2099, 1, 9), 3)
    rows = [[d.isoformat(), s, "10.00", "10.00"] for d in dates for s in ("AAA", "BBB")]
    p = panel_from_rows(HEADER, rows)
    r = run(p, ewh_policy, first=1)
    assert r.summary["max_drawdown"] == pytest.approx(1 - 1 / (1 + K), rel=1e-12)
    assert r.summary["final_value"] == pytest.approx(CASH0 / (1 + K), rel=1e-14)


def test_momentum_selection_rules():
    syms = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG")
    scores = np.array([0.1, 0.1, 0.0, -0.2, 0.3, 0.05, 0.1])
    assert momentum_selection(syms, scores, 5) == [4, 0, 1, 6, 5]   # tie AAA<BBB<GGG; 0 excluded
    assert momentum_selection(syms, scores, 2) == [4, 0]
    assert momentum_selection(syms, np.array([0.0] * 7), 5) == []


def test_momentum_policy_weights_and_history(full_panel):
    pol = make_momentum_policy(4, 5, "equal_selected")
    r = run(full_panel, pol)
    assert all(d.action == "TARGET" for d in r.decisions)      # weekly rebalance
    for d, t in zip(r.decisions, range(Q2_FIRST, 25)):
        c = full_panel.closes
        score = np.log(c[t - 1] / c[t - 5])
        chosen = momentum_selection(full_panel.symbols, score, 5)
        exp = np.zeros(7)
        if chosen:
            exp[chosen] = 1 / len(chosen)
        assert np.array_equal(d.weights, exp)
    # fixed-slot mode leaves unused slots in cash
    r2 = run(full_panel, make_momentum_policy(4, 5, "fixed_slot"))
    for d in r2.decisions:
        assert set(np.round(d.weights[d.weights > 0], 12)) <= {0.2}
    # insufficient history (fill week 2 has only 2 closes) -> HOLD, stays in cash
    r3 = run(full_panel, pol, first=2)
    assert [d.action for d in r3.decisions[:3]] == [HOLD, HOLD, HOLD]
    assert r3.decisions[3].action == "TARGET"   # fill week 5: closes 0..4 available


def test_momentum_all_negative_goes_to_cash():
    dates = weekly_dates(dt.date(2099, 1, 9), 8)
    rows = []
    for i, d in enumerate(dates):
        for s, base in (("AAA", 50.0), ("BBB", 30.0)):
            px = base * (0.95 ** i)
            rows.append([d.isoformat(), s, f"{px:.4f}", f"{px:.4f}"])
    p = panel_from_rows(HEADER, rows)
    r = run(p, make_momentum_policy(4, 5), first=5)
    assert all(d.action == "TARGET" and d.weights.sum() == 0 for d in r.decisions)
    assert r.summary["final_value"] == CASH0 and r.summary["total_fees"] == 0.0


# ---------------------------------------------------------------- clock
def test_context_is_pre_close_only(full_panel):
    seen = []

    def spy(ctx):
        t = len(ctx.dates)
        assert ctx.decision_date == full_panel.dates[t - 1]
        assert ctx.opens.shape == ctx.closes.shape == (t, 7)
        assert np.array_equal(ctx.closes, full_panel.closes[:t])
        with pytest.raises(ValueError):
            ctx.closes[0, 0] = 1.0
        with pytest.raises(ValueError):
            ctx.shares[0] = 1.0
        assert ctx.last_close_value == pytest.approx(ctx.cash + float(ctx.shares @ ctx.closes[-1]))
        seen.append(t)
        return np.full(7, 1 / 7) if ctx.decision_number % 2 == 0 else HOLD

    run(full_panel, spy)
    assert seen == list(range(Q2_FIRST, 25))


def test_perturbation_audit_passes_honest_policies(full_panel):
    kw = dict(first_fill=Q2_FIRST, initial_cash=CASH0, fee_rate=K)
    for fac in (lambda: cash_policy, lambda: ewh_policy, lambda: make_momentum_policy()):
        assert perturbation_audit(full_panel, fac, **kw) == []


def test_perturbation_audit_catches_engine_off_by_one(full_panel, monkeypatch):
    import uci_ledger.engine as eng
    orig = eng.build_context

    def leaky(panel, t, acct, dn, ic, *a):  # simulated engine bug: exposes week t's row
        return orig(panel, min(t + 1, panel.n_weeks), acct, dn, ic, *a)

    monkeypatch.setattr(eng, "build_context", leaky)
    kw = dict(first_fill=Q2_FIRST, initial_cash=CASH0, fee_rate=K)
    assert perturbation_audit(full_panel, lambda: make_momentum_policy(), **kw) != []


def test_perturbation_audit_scope_limit_out_of_band_reads(full_panel):
    """Documented limit: a policy that reads prices out of band (captured object, file,
    global) instead of through the context is NOT detected by this audit. Such access
    must be excluded by input separation and code review, or by precommitted orders."""
    def peeking_factory(panel=full_panel):
        def cheat(ctx):
            t = len(ctx.dates)
            up = panel.opens[t] > panel.closes[t - 1]
            return up / max(up.sum(), 1)
        return cheat

    kw = dict(first_fill=Q2_FIRST, initial_cash=CASH0, fee_rate=K)
    assert perturbation_audit(full_panel, peeking_factory, **kw) == []


def test_bad_policy_outputs(full_panel):
    for bad in (None, "BUY", {"ZZZ": 0.1}, [0.5] * 7, np.full(6, 0.1), {"AAA": -0.1}):
        with pytest.raises(PolicyError):
            run(full_panel, lambda ctx, b=bad: b)
    with pytest.raises(PolicyError):
        run_policy(full_panel, cash_policy, first_fill=0, initial_cash=CASH0, fee_rate=K,
                   name="x", label="t")


# ---------------------------------------------------------------- independent rational ledger
def rational_reference(panel_rows, symbols, dates, first, decisions, k):
    """Fraction-exact ledger written independently of uci_ledger; returns all mark values."""
    px = {(r[0], r[1]): (F(r[2]), F(r[3])) for r in panel_rows}
    k = F(k)
    cash, sh = F(int(CASH0)), {s: F(0) for s in symbols}
    marks = [cash]
    for dec, d in zip(decisions, dates[first:]):
        ds = d.isoformat()
        o = {s: px[(ds, s)][0] for s in symbols}
        V = cash + sum(sh[s] * o[s] for s in symbols)
        marks.append(V)
        if dec is not None:
            w = {s: F(x) for s, x in zip(symbols, dec)}
            old = {s: sh[s] * o[s] for s in symbols}
            roots = set()
            for sig in itertools.product((-1, 1), repeat=len(symbols)):
                sg = dict(zip(symbols, sig))
                v = (V + k * sum(sg[s] * old[s] for s in symbols)) / \
                    (1 + k * sum(sg[s] * w[s] for s in symbols))
                if all(sg[s] * (w[s] * v - old[s]) >= 0 for s in symbols):
                    roots.add(v)
            assert len(roots) == 1
            v = roots.pop()
            sh = {s: w[s] * v / o[s] for s in symbols}
            cash = v * (1 - sum(w.values()))
        marks.append(cash + sum(sh[s] * o[s] for s in symbols))
        marks.append(cash + sum(sh[s] * px[(ds, s)][1] for s in symbols))
    return marks


def test_engine_matches_rational_reference():
    syms = ["AAA", "BBB", "CCC"]
    dates = weekly_dates(dt.date(2099, 1, 9), 9)
    from conftest import synth_rows
    rows = synth_rows(syms, dates, seed=99, vol=0.08)
    p = panel_from_rows(HEADER, rows)
    script = [[F(1, 3)] * 3, None, [F(1, 2), 0, F(1, 4)], [0, 0, 0], None,
              [F(7, 10), F(1, 10), F(1, 5)], [F(1, 10), F(1, 10), F(1, 10)], [0, F(1), 0]]
    first = 1

    def policy(ctx):
        d = script[ctx.decision_number]
        return HOLD if d is None else np.array([float(x) for x in d])

    for k in (0.0, K, 0.05):
        r = run(p, policy, first=first, k=k)
        ref = rational_reference(rows, syms, dates, first, script, k)
        got = [m["value"] for m in r.marks]
        assert len(got) == len(ref)
        for g, e in zip(got, ref):
            assert g == pytest.approx(float(e), rel=1e-12)


# ---------------------------------------------------------------- order files
def test_order_file_roundtrip_and_replay(tmp_path, full_panel):
    mom = make_momentum_policy()
    live = run(full_panel, mom, name="MOM")
    doc = orders_from_run(live)
    digest = dump_orders(doc, tmp_path / "o.json")
    assert len(digest) == 64
    doc2 = load_orders(tmp_path / "o.json")
    replay = run(full_panel, order_file_policy(doc2, full_panel, Q2_FIRST), name="file")
    assert decisions_equal(live, replay) == []
    assert [m["value"] for m in replay.marks] == [m["value"] for m in live.marks]
    assert replay_audit(doc2, full_panel, make_momentum_policy, first_fill=Q2_FIRST,
                        initial_cash=CASH0, fee_rate=K) == []
    # tampered file is caught by the replay audit
    tampered = json.loads(json.dumps(doc2))
    tampered["decisions"][3] = dict(tampered["decisions"][3], action="HOLD")
    tampered["decisions"][3].pop("weights", None)
    assert replay_audit(tampered, full_panel, make_momentum_policy, first_fill=Q2_FIRST,
                        initial_cash=CASH0, fee_rate=K) != []


def _base_doc(panel):
    return dict(schema="uci-demo-orders/v1", strategy="S", symbols=list(panel.symbols),
                decisions=[dict(decision_date=panel.dates[t - 1].isoformat(),
                                fill_date=panel.dates[t].isoformat(), action="HOLD")
                           for t in range(Q2_FIRST, 25)])


@pytest.mark.parametrize("mutate", [
    lambda d: d["decisions"].pop(),                                        # missing week
    lambda d: d["decisions"].append(dict(d["decisions"][-1])),             # extra week
    lambda d: d["decisions"][0].update(decision_date="2099-03-26"),        # wrong clock
    lambda d: d["decisions"][0].update(fill_date=d["decisions"][1]["fill_date"]),
    lambda d: d["decisions"][0].update(weights={"AAA": 0.5}),              # HOLD w/ weights
    lambda d: d["decisions"][0].update(action="TARGET", weights={"AAA": 0.6, "BBB": 0.6}),
    lambda d: d["decisions"][0].update(action="TARGET", weights={"ZZZ": 0.1}),
    lambda d: d["decisions"][0].update(action="TARGET", weights={"AAA": -0.1}),
    lambda d: d["decisions"][0].update(action="TARGET", weights={"AAA": True}),
    lambda d: d["decisions"][0].update(action="TARGET"),                   # no weights
    lambda d: d["decisions"][0].update(action="BUY"),
    lambda d: d["decisions"][0].update(note="x"),                          # unknown key
    lambda d: d.update(extra=1),
    lambda d: d.update(schema="v0"),
    lambda d: d.update(symbols=d["symbols"][:-1]),
])
def test_order_file_rejections(full_panel, mutate):
    doc = _base_doc(full_panel)
    validate_orders(doc, full_panel, Q2_FIRST)  # base doc is valid
    mutate(doc)
    with pytest.raises(OrderFileError):
        validate_orders(doc, full_panel, Q2_FIRST)


def test_order_file_rejects_nan(tmp_path):
    (tmp_path / "n.json").write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(OrderFileError):
        load_orders(tmp_path / "n.json")


# ---------------------------------------------------------------- report
def test_write_run(tmp_path, full_panel):
    r = run(full_panel, make_momentum_policy(), name="MOM")
    out = write_run(r, tmp_path)
    for f in ("decisions.csv", "fills.csv", "marks.csv", "holdings.csv", "summary.json"):
        assert (out / f).exists()
    s = json.loads((out / "summary.json").read_text())
    assert s["final_value"] == r.summary["final_value"]
    assert len((out / "marks.csv").read_text().splitlines()) == 1 + 1 + 3 * 13
    with pytest.raises(FileExistsError):
        write_run(r, tmp_path)


# ---------------------------------------------------------------- protocol additions
def test_fullfile_supplement_from_first_open(full_panel):
    with pytest.raises(PolicyError):
        run_policy(full_panel, ewh_policy, first_fill=0, initial_cash=CASH0, fee_rate=K,
                   name="x", label="t")
    seen = []

    def ewh_spy(ctx):
        seen.append((ctx.decision_date, ctx.closes.shape[0]))
        return ewh_policy(ctx)

    r = run_policy(full_panel, ewh_spy, first_fill=0, initial_cash=CASH0, fee_rate=K,
                   name="FULL_EWH", label="secondary", allow_pre_history_start=True)
    assert seen[0] == (None, 0) and r.marks[0]["date"] == "" and r.marks[0]["week_index"] == -1
    shares = (CASH0 / (1 + K) / 7) / np.asarray(full_panel.opens[0])
    assert r.summary["final_value"] == pytest.approx(float(shares @ full_panel.closes[-1]), rel=1e-13)
    assert r.summary["n_weeks"] == 25
    # MOM with empty / short history stays in cash
    r2 = run_policy(full_panel, make_momentum_policy(4, 5, "fixed_slot"), first_fill=0,
                    initial_cash=CASH0, fee_rate=K, name="m", label="t", allow_pre_history_start=True)
    assert [d.action for d in r2.decisions[:5]] == [HOLD] * 5 and r2.decisions[5].action == "TARGET"


def test_order_files_need_prior_close(full_panel):
    with pytest.raises(OrderFileError):
        validate_orders(_base_doc(full_panel), full_panel, 0)


def test_postfill_metrics(full_panel):
    r = run(full_panel, ewh_policy)
    post = [m for m in r.marks if m["kind"] == "open_post"]
    assert r.summary["mean_postfill_equity_dollars"] == pytest.approx(np.mean([m["equity"] for m in post]))
    assert r.summary["mean_postfill_equity_exposure"] == pytest.approx(
        np.mean([m["equity"] / m["value"] for m in post]))
