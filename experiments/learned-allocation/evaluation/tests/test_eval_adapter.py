"""Frozen adapter vs the sibling implementation, on a tiny invented market only.

Uses randomly initialised (untrained, perturbed) actors so the test exercises the
interface and the two independent ledgers; it says nothing about learning.
"""

import json
import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from laeval import run_book  # noqa: E402
from laeval.adapter_learned_allocation import (FeeConfigError, FrozenCheckpointPolicy,  # noqa: E402
                                              _impl, evaluate_run_dir, panel_from_arrays,
                                              resolve_fee_rate)


def _make_run(d, fee: float):
    _impl()
    from learned_allocation.actor import build_actor
    from learned_allocation.adapter import save_checkpoint
    from learned_allocation.evaluate import (cash_policy, evaluate, ew_buy_and_hold_policy,
                                             frozen_actor_policy)
    from learned_allocation.synthetic import MarketSpec, generate_market

    spec = MarketSpec(n_sessions=40, n_stocks=3, seed=5, lag_body_beta=0.4)
    mkt = generate_market(spec)
    X = torch.from_numpy(mkt.X)
    start, end = 20, 40
    g = torch.Generator().manual_seed(123)
    arms, evals = {}, {}
    for arm, seed in (("R", 1), ("I", 2)):
        a = build_actor(seed)
        with torch.no_grad():
            for p in a.parameters():
                p.add_(0.8 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        cfg = {"fee_rate": fee, "lookback": a.lookback}
        sha = save_checkpoint(a, d / f"actor_{arm}.pt", meta={"arm": arm, "test": True, "config": cfg})
        arms[arm] = {"checkpoint_param_sha256": sha, "config": cfg}
        evals[arm] = evaluate(frozen_actor_policy(a), X, start, end, a.lookback, name=arm,
                              fee_rate=fee).summary()
    L = 5
    evals["cash"] = evaluate(cash_policy, X, start, end, L, name="cash", fee_rate=fee).summary()
    evals["ew_buy_and_hold"] = evaluate(ew_buy_and_hold_policy, X, start, end, L, name="ew",
                                        fee_rate=fee).summary()
    rep = {"synthetic_only": True, "scenario": "test", "market_spec": spec.to_dict(),
           "synthetic_X_sha256": hashlib.sha256(np.ascontiguousarray(mkt.X).tobytes()).hexdigest(),
           "split": {"train_sessions": [0, start], "eval_decisions": [start, end]},
           "arms": arms, "evaluation": evals}
    (d / "report.json").write_text(json.dumps(rep))
    return d


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return _make_run(tmp_path_factory.mktemp("la_run_10bp"), 0.001)


@pytest.fixture(scope="module")
def run_dir_50bp(tmp_path_factory):
    return _make_run(tmp_path_factory.mktemp("la_run_50bp"), 0.005)


def test_independent_ledger_matches_implementer_on_invented_tape(run_dir):
    out = evaluate_run_dir(run_dir)
    assert [b["name"] for b in out["books"]] == ["CASH", "EW_BUY_HOLD", "R", "I"]
    assert out["window"]["first_decision"] == 20 and out["window"]["last_decision"] == 39
    xc = out["learned_allocation"]["ending_value_crosscheck"]
    assert set(xc) == {"CASH", "EW_BUY_HOLD", "R", "I"}
    for name, v in xc.items():
        assert v["abs_diff_usd"] < 1e-6, (name, v)
    by = {b["name"]: b for b in out["books"]}
    assert by["CASH"]["summary"]["ending_usd"] == "10000"
    for arm in ("R", "I"):
        s = by[arm]["summary"]
        assert s["n_decisions"] == 20 and s["float64_crosscheck_max_abs_diff_usd"] < 1e-6
        for t in by[arm]["trace"]:
            assert 0.0 <= float(t["action"]["keep"]) <= 1.0


def test_tampered_report_rejected(run_dir, tmp_path):
    rep = json.loads((run_dir / "report.json").read_text())
    for patch in ({"synthetic_only": False}, {"synthetic_X_sha256": "0" * 64}):
        bad = tmp_path / ("bad_" + next(iter(patch)))
        bad.mkdir()
        for f in ("actor_R.pt", "actor_I.pt"):
            (bad / f).write_bytes((run_dir / f).read_bytes())
        (bad / "report.json").write_text(json.dumps({**rep, **patch}))
        with pytest.raises(Exception):
            evaluate_run_dir(bad)


def test_adapter_refuses_insufficient_history(run_dir):
    from learned_allocation.synthetic import MarketSpec, generate_market
    mkt = generate_market(MarketSpec(n_sessions=10, n_stocks=3, seed=9))
    panel = panel_from_arrays(mkt.open, mkt.close, provenance="tiny invented tape")
    pol = FrozenCheckpointPolicy(run_dir / "actor_R.pt")
    with pytest.raises(ValueError):
        run_book(panel, pol)  # decision 1 sees only session 0
    r = run_book(panel, FrozenCheckpointPolicy(run_dir / "actor_R.pt"), first_decision=6)
    assert r["summary"]["n_decisions"] == 4


def test_locked_50bp_rate_applied_to_all_books_and_both_ledgers(run_dir_50bp):
    out = evaluate_run_dir(run_dir_50bp)
    assert out["config"]["fee_rate_each_side"] == "0.005"
    assert out["learned_allocation"]["locked_fee_rate_each_side"] == "0.005"
    for b in out["books"]:
        s = b["summary"]
        assert s["fee_rate_each_side"] == "0.005"
        assert s["float64_crosscheck_max_abs_diff_usd"] < 1e-6
        for t in b["trace"]:
            for o in t["orders"]:
                assert abs(float(o["fee"]) - 0.005 * float(o["notional"])) < 1e-9
    for name, v in out["learned_allocation"]["ending_value_crosscheck"].items():
        assert v["abs_diff_usd"] < 1e-6, (name, v)
    ew = next(b for b in out["books"] if b["name"] == "EW_BUY_HOLD")
    assert abs(float(ew["summary"]["total_fees_usd"]) - 10000 * 0.005 / 1.005) < 1e-9


def _copy_run(src, dst, patch_report=None, patch_meta=None):
    dst.mkdir()
    rep = json.loads((src / "report.json").read_text())
    if patch_report:
        patch_report(rep)
    (dst / "report.json").write_text(json.dumps(rep))
    for arm in ("R", "I"):
        payload = torch.load(src / f"actor_{arm}.pt", weights_only=True)
        if patch_meta:
            patch_meta(arm, payload["meta"])
        torch.save(payload, dst / f"actor_{arm}.pt")
    return dst


def _set(arm, value):
    def f(rep):
        if value is _DEL:
            del rep["arms"][arm]["config"]["fee_rate"]
        else:
            rep["arms"][arm]["config"]["fee_rate"] = value
    return f


_DEL = object()


@pytest.mark.parametrize("patch", [
    _set("R", _DEL), _set("I", _DEL), _set("I", 0.005), _set("R", 0.0011),
    _set("R", float("nan")), _set("I", "inf"), _set("R", -0.001), _set("I", 1.0),
    _set("R", True), _set("I", None), _set("R", "ten bp"),
    lambda rep: rep.update({"fee_rate": 0.002}),
    lambda rep: rep["arms"]["I"].pop("config"),
    lambda rep: rep.pop("arms"),
])
def test_bad_fee_config_rejected_before_scoring(run_dir, tmp_path, patch):
    bad = _copy_run(run_dir, tmp_path / "bad", patch_report=patch)
    with pytest.raises(FeeConfigError):
        evaluate_run_dir(bad)


def test_checkpoint_meta_fee_conflict_rejected(run_dir, tmp_path):
    def meta(arm, m):
        if arm == "I":
            m["config"]["fee_rate"] = 0.005
    bad = _copy_run(run_dir, tmp_path / "bad_meta", patch_meta=meta)
    with pytest.raises(FeeConfigError):
        evaluate_run_dir(bad)


def test_fee_rejection_happens_before_any_checkpoint_or_market_use(run_dir, tmp_path):
    rep = json.loads((run_dir / "report.json").read_text())
    rep["arms"]["I"]["config"]["fee_rate"] = 0.003
    with pytest.raises(FeeConfigError):
        resolve_fee_rate(rep)  # report-only check: no files touched
    d = tmp_path / "no_ckpt"
    d.mkdir()
    (d / "report.json").write_text(json.dumps(rep))
    with pytest.raises(FeeConfigError):  # conflict found before the missing .pt files matter
        evaluate_run_dir(d)
