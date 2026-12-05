"""Fit pipeline, CSV guards and inference API on invented data only."""
import csv
import datetime as dt
import json

import numpy as np
import pytest

import active_models as am
import fit_q1
import uci_core as core
from conftest import fabricated_market


def _weekly_labels(T, start=dt.date(2011, 1, 7)):
    return [(start + dt.timedelta(days=7 * i)).isoformat() for i in range(T)]


def _write_csv(path, dates, tickers, O, C, header=("date", "stock", "open", "close"),
               fmt="iso", dollar=False, extra=None):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(header) + ([extra] if extra else []))
        for t, d in enumerate(dates):
            ds = d if fmt == "iso" else dt.date.fromisoformat(d).strftime("%m/%d/%Y").lstrip("0")
            for j, s in enumerate(tickers):
                o, c = repr(float(O[t, j])), repr(float(C[t, j]))
                if dollar:
                    o, c = "$" + o, "$" + c
                w.writerow([ds, s, o, c] + (["1.0"] if extra else []))


@pytest.fixture(scope="module")
def fitted():
    _, tickers, O, C = fabricated_market(T=12, n=30, seed=7, mom=0.3)
    dates = _weekly_labels(12)
    cap, summ, arrs = fit_q1.fit_all(dates, tickers, O, C)
    return dates, tickers, O, C, cap, summ, arrs


def test_counts_match_protocol(fitted):
    dates, tickers, O, C, cap, summ, arrs = fitted
    assert summ["DIRECT"]["n_rows"] == 6 * 30           # t = 4..9
    assert summ["TRANSITION"]["n_rows"] == 7 * 30       # t = 4..10
    assert arrs["transition_residuals"].shape == (7, 30, 2)
    ps = summ["policy_search"]
    assert ps["n_starts"] == 6
    assert ps["generated_branches_per_candidate"] == 6 * 49
    assert ps["generated_branches_total"] == 6 * 49 * 25
    assert ps["distinct_real_weeks_in_recorded_episodes"] == 12
    assert arrs["recorded_rewards"].shape == (25, 6) and arrs["model_rewards"].shape == (25, 6)


def test_cash_candidate_scores_zero(fitted):
    *_, arrs = fitted
    assert np.all(arrs["recorded_rewards"][0] == 0.0) and np.all(arrs["model_rewards"][0] == 0.0)


def test_selection_rules(fitted):
    *_, cap, summ, arrs = fitted
    rec = arrs["recorded_rewards"].mean(1)
    comb = 0.5 * rec + 0.5 * arrs["model_rewards"].mean(1)
    assert cap["REPLAY"]["index"] == core.select_policy(list(rec))
    assert cap["IMAGINE"]["index"] == core.select_policy(list(comb))
    np.testing.assert_allclose(summ["policy_search"]["imagine_combined_score"], comb)
    assert summ["policy_search"]["same_policy_selected"] == (cap["REPLAY"]["index"] == cap["IMAGINE"]["index"])


def test_residuals_reproduce_real_next_week(fitted):
    """Centre + its own residual date at the real training date reproduces the real week exactly."""
    dates, tickers, O, C, cap, summ, arrs = fitted
    model, resid, X, Y, ts = fit_q1.fit_transition(O, C)
    for d, t in enumerate(ts):
        O2, C2 = fit_q1.imagined_step(model, O[: t + 1], C[: t + 1], resid[d])
        np.testing.assert_allclose(O2[-1], O[t + 1], rtol=1e-12)
        np.testing.assert_allclose(C2[-1], C[t + 1], rtol=1e-12)
    # intercept unpenalized and features centred -> residuals sum to zero per output (pooled, not by name)
    np.testing.assert_allclose(resid.reshape(-1, 2).mean(0), 0.0, atol=1e-15)


def test_imagined_scores_do_not_read_real_future(fitted):
    dates, tickers, O, C, cap, summ, arrs = fitted
    model, resid, *_ = fit_q1.fit_transition(O, C)
    base = fit_q1.imagined_scores(O, C, [5], model, resid)
    O2, C2 = O.copy(), C.copy()
    O2[6:] *= 3.0
    C2[6:] *= 0.2
    np.testing.assert_array_equal(fit_q1.imagined_scores(O2, C2, [5], model, resid), base)


def test_imagined_enumerates_all_ordered_pairs():
    _, _, O, C = fabricated_market(T=8, n=4, seed=3)
    model, resid, *_ = fit_q1.fit_transition(O, C)     # residual dates t=4..6 -> 3
    D = resid.shape[0]
    p = core.CANDIDATES[1]
    dec = lambda O_h, C_h: core.policy_weights(p, C_h)
    manual = []
    for d1 in range(D):
        for d2 in range(D):
            O1, C1 = fit_q1.imagined_step(model, O[:5], C[:5], resid[d1])
            O2, C2 = fit_q1.imagined_step(model, O1, C1, resid[d2])
            manual.append(core.two_step_reward(dec, O2, C2, 4))
    got = fit_q1.imagined_scores(O, C, [4], model, resid)[1, 0]
    assert len(manual) == 9 and abs(got - np.mean(manual)) < 1e-15


def test_policy_search_finds_planted_momentum_and_cash_in_crash():
    _, tickers, O, C = fabricated_market(T=12, n=10, seed=11, drift=-0.05)
    cap, summ, _ = fit_q1.fit_all(_weekly_labels(12), tickers, O, C)
    assert cap["REPLAY"]["name"] == "CASH"              # everything falls 5%/week -> stay in cash
    O = np.ones((12, 10))
    C = np.ones((12, 10))
    for t in range(12):                                  # stock 0 rises steadily; others flat
        O[t, 0] = 1.03 ** t
        C[t, 0] = 1.03 ** t * 1.02
    cap, summ, _ = fit_q1.fit_all(_weekly_labels(12), tickers, O, C)
    assert cap["REPLAY"]["policy"]["dir"] == 1 and cap["REPLAY"]["policy"]["K"] == 3


def test_fit_is_deterministic(fitted):
    dates, tickers, O, C, cap, summ, arrs = fitted
    cap2, summ2, _ = fit_q1.fit_all(dates, tickers, O, C)
    assert json.dumps(cap, sort_keys=True) == json.dumps(cap2, sort_keys=True)


# ------------------------------------------------------------------ CSV
def test_csv_guards(tmp_path):
    _, tickers, O, C = fabricated_market(T=8, n=3, seed=4)
    dates = _weekly_labels(8)
    ok = tmp_path / "ok.csv"
    _write_csv(ok, dates, tickers, O, C, fmt="us", dollar=True)
    d = fit_q1.load_q1_csv(ok)
    np.testing.assert_array_equal(d["opens"], O)
    assert d["dates"] == dates and d["tickers"] == tickers
    bad = tmp_path / "extra.csv"
    _write_csv(bad, dates, tickers, O, C, extra="next_weeks_open")
    with pytest.raises(ValueError, match="columns"):
        fit_q1.load_q1_csv(bad)
    q2 = tmp_path / "q2.csv"
    _write_csv(q2, _weekly_labels(8, dt.date(2011, 3, 4)), tickers, O, C)
    with pytest.raises(ValueError, match="2011-04-01"):
        fit_q1.load_q1_csv(q2)
    O0 = O.copy(); O0[2, 1] = 0.0
    zp = tmp_path / "zero.csv"
    _write_csv(zp, dates, tickers, O0, C)
    with pytest.raises(ValueError, match="positive"):
        fit_q1.load_q1_csv(zp)
    dup = tmp_path / "dup.csv"
    _write_csv(dup, dates, tickers, O, C)
    with open(dup, "a", newline="") as fh:
        fh.write(f"{dates[0]},{tickers[0]},1.0,1.0\n")
    with pytest.raises(ValueError, match="duplicate"):
        fit_q1.load_q1_csv(dup)
    gap = tmp_path / "gap.csv"
    _write_csv(gap, dates, tickers, O, C)
    lines = open(gap).read().splitlines()
    open(gap, "w").write("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="coverage"):
        fit_q1.load_q1_csv(gap)


def test_split_flags_reported_not_corrected():
    dates = _weekly_labels(3)
    O = np.array([[10.0], [10.0], [5.0]])
    C = np.array([[10.0], [10.0], [5.0]])
    f = fit_q1.split_flags(dates, ["A"], O, C)
    assert {x["kind"] for x in f} == {"open/open", "close/close", "prior-close/next-open"}
    assert O[2, 0] == 5.0


def test_end_to_end_fit_once_and_api(tmp_path):
    _, tickers, O, C = fabricated_market(T=12, n=30, seed=9)
    dates = _weekly_labels(12)
    p = tmp_path / "train.csv"
    _write_csv(p, dates, tickers, O, C)
    out = tmp_path / "fit"
    rc = fit_q1.fit_from_csv(p, out)
    assert rc["capsule_sha256"] == fit_q1.sha256_file(out / "capsule.json")
    with pytest.raises(SystemExit):
        fit_q1.fit_from_csv(p, out)                     # fit once only
    cap = am.load_capsule(out / "capsule.json", rc["capsule_sha256"])
    with pytest.raises(ValueError):
        am.load_capsule(out / "capsule.json", "0" * 64)
    npz = np.load(out / "fit_arrays.npz", allow_pickle=False)
    assert npz["transition_residuals"].shape == (7, 30, 2)
    # invented "later" weeks appended to Q1 history
    _, _, O2, C2 = fabricated_market(T=20, n=30, seed=9)
    for arm in am.ARMS:
        for t in range(4, 20):
            w = am.weights(cap, arm, O2[: t + 1], C2[: t + 1], tickers)
            assert w.shape == (30,) and np.all(w >= 0) and w.sum() <= 1 + 1e-12
            if arm != "DIRECT":
                np.testing.assert_array_equal(w, core.policy_weights(cap[arm]["policy"], C2[: t + 1]))
        assert am.weights(cap, arm, O2[:4], C2[:4], tickers).sum() == 0     # < 5 weeks -> cash
    # path form works and equals dict form
    np.testing.assert_array_equal(am.weights(str(out / "capsule.json"), "DIRECT", O2, C2, tickers),
                                  am.weights(cap, "DIRECT", O2, C2, tickers))


def test_api_validation(fitted):
    dates, tickers, O, C, cap, *_ = fitted
    cap = json.loads(json.dumps(cap))                   # JSON round trip
    with pytest.raises(ValueError):
        am.weights(cap, "ORACLE", O, C, tickers)
    with pytest.raises(ValueError):
        am.weights(cap, "DIRECT", O, C, list(reversed(tickers)))
    with pytest.raises(ValueError):
        am.weights(cap, "DIRECT", O[:-1], C, tickers)
    Cn = C.copy(); Cn[3, 2] = np.nan
    with pytest.raises(ValueError):
        am.weights(cap, "REPLAY", O, Cn, tickers)
    w_json = am.weights(cap, "DIRECT", O, C, tickers)
    m = cap["DIRECT"]["ridge"]
    model = {k: np.array(v) for k, v in m.items()}
    np.testing.assert_array_equal(w_json, core.direct_weights(model, O, C))


def test_api_decision_ignores_nothing_but_given_rows(fitted):
    """Decision at t equals the in-training decision at t, regardless of later rows."""
    dates, tickers, O, C, cap, *_ = fitted
    for arm in am.ARMS:
        a = am.weights(cap, arm, O[:8], C[:8], tickers)
        O2, C2 = O.copy(), C.copy()
        O2[8:] *= 7
        C2[8:] *= 0.1
        np.testing.assert_array_equal(a, am.weights(cap, arm, O2[:8], C2[:8], tickers))


def test_lock_verification(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        fit_q1.verify_lock(tmp_path / "missing.json")
    f = tmp_path / "x.py"
    f.write_text("a=1")
    lock = tmp_path / "L.json"
    monkeypatch.setattr(fit_q1, "HERE", tmp_path)
    lock.write_text(json.dumps({"files": {"x.py": fit_q1.sha256_file(f)}, "tests_passed": True,
                                "combined_sha256": "z"}))
    assert fit_q1.verify_lock(lock)["combined_sha256"] == "z"
    f.write_text("a=2")
    with pytest.raises(SystemExit):
        fit_q1.verify_lock(lock)
