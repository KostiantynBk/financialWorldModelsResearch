import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from learned_allocation.actor import Actor, build_actor
from learned_allocation.adapter import FrozenPolicy, save_checkpoint
from learned_allocation.evaluate import (cash_policy, evaluate, ew_buy_and_hold_policy, ew_rebalanced_policy,
                                         frozen_actor_policy)
from learned_allocation.reader import UnsupportedDataError, read_panel, validate_panel
from learned_allocation.synthetic import MarketSpec, generate_market

SRC = Path(__file__).resolve().parents[1] / "src"


def _mkt():
    return generate_market(MarketSpec(n_sessions=120, n_stocks=4, seed=9, body_drift=0.001))


def _rich_actor():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        a = Actor(lookback=5, hidden=16)
        for p in a.parameters():
            torch.nn.init.normal_(p, std=0.4)
    return a


def test_evaluator_imports_no_world_model_or_trainer():
    code = ("import sys; sys.path.insert(0, r'%s'); import learned_allocation.evaluate, learned_allocation.adapter; "
            "bad=[m for m in sys.modules if m.endswith(('world_model','train','rollout'))]; assert not bad, bad" % SRC)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_benchmarks_exact_accounting():
    X = torch.from_numpy(_mkt().X)
    c = evaluate(cash_policy, X, 10, 120, 5)
    assert c.ending_value == 10_000.0 and c.total_fees == 0.0 and c.frac_steps_zero_stock == 1.0
    bh = evaluate(ew_buy_and_hold_policy, X, 10, 120, 5)
    assert abs(bh.total_fees - 0.001 * 10_000 / 1.001) < 1e-9  # one entry fill, no terminal liquidation
    assert bh.frac_steps_keep_only == (110 - 1) / 110
    assert bh.frac_steps_all_stock == 1.0
    rb = evaluate(ew_rebalanced_policy, X, 10, 120, 5)
    assert rb.total_fees > bh.total_fees


def test_frozen_actor_eval_is_deterministic_and_causal():
    a = _rich_actor()
    X = torch.from_numpy(_mkt().X)
    e1 = evaluate(frozen_actor_policy(a), X, 10, 120, 5, actor=a)
    e2 = evaluate(frozen_actor_policy(a), X, 10, 120, 5, actor=a)
    assert e1.marks == e2.marks
    X2 = X.clone()
    X2[80:] = X2[80:] * -3.0
    e3 = evaluate(frozen_actor_policy(a), X2, 10, 120, 5, actor=a)
    assert e3.marks[:80 - 10 + 1] == e1.marks[:80 - 10 + 1]  # marks through close 79 unaffected by later sessions


def test_checkpoint_adapter_roundtrip_and_conventions(tmp_path):
    a = _rich_actor()
    h = save_checkpoint(a, tmp_path / "a.pt")
    fp = FrozenPolicy.from_checkpoint(tmp_path / "a.pt")
    assert fp.param_sha256 == h
    m = _mkt()
    k = 40
    shares = np.array([3.0, 0.0, 10.0, 1.0])
    ctx = {"opens": m.open[:k], "closes": m.close[:k], "cash": 2500.0, "shares": shares}
    alloc = fp.allocation(ctx)
    X = torch.from_numpy(m.X)
    direct = a(X[k - 5:k].unsqueeze(0), torch.tensor([2500.0], dtype=torch.float64),
               torch.from_numpy(shares * m.close[k - 1]).unsqueeze(0))[0]
    assert np.allclose(alloc, direct.detach().numpy(), atol=1e-12)
    keep, w_cash, w = fp(ctx)
    assert 0 <= keep <= 1 and (w >= 0).all() and abs(w_cash + w.sum() - 1) < 1e-12
    perm = [2, 0, 3, 1]
    ctx_p = {"opens": m.open[:k][:, perm], "closes": m.close[:k][:, perm], "cash": 2500.0, "shares": shares[perm]}
    keep_p, wc_p, w_p = fp(ctx_p)
    assert abs(keep_p - keep) < 1e-12 and np.allclose(w_p, w[perm], atol=1e-12)


def test_adapter_hold_mapping():
    a = build_actor(0)
    with torch.no_grad():
        a.book_head[-1].bias[:] = torch.tensor([50.0, 0.0], dtype=torch.float64)
    m = _mkt()
    keep, wc, w = FrozenPolicy(a)({"opens": m.open[:20], "closes": m.close[:20], "cash": 1.0, "shares": np.ones(4)})
    assert keep == 1.0 and wc == 1.0 and (w == 0).all()


def _save(tmp_path, **arrays):
    p = tmp_path / "p.npz"
    np.savez(p, **arrays)
    return p


def test_file_reader_refuses_before_touching_path(tmp_path, monkeypatch):
    """Real input is disabled unconditionally: the gate fires before any
    filesystem access, and no label, hash or argument can clear it."""
    import builtins
    import inspect
    import os

    m = _mkt()
    labelled = _save(tmp_path, open=m.open, close=m.close, provenance=np.array("synthetic"))
    touched = []

    def trap(*a, **k):
        touched.append(a[:1])
        raise AssertionError("price path was touched before the gate")

    monkeypatch.setattr(np, "load", trap)
    monkeypatch.setattr(builtins, "open", trap)
    monkeypatch.setattr(os, "stat", trap)
    monkeypatch.setattr(Path, "open", trap)
    for target in (labelled, str(labelled), tmp_path / "does_not_exist.npz"):
        with pytest.raises(UnsupportedDataError):
            read_panel(target)
    assert touched == []
    assert list(inspect.signature(read_panel).parameters) == ["path"]  # no unlock argument


def test_validate_panel_is_structural_only():
    m = _mkt()
    assert validate_panel(m.open, m.close).open.shape == (120, 4)
    bad_open = m.open.copy()
    bad_open[5, 2] = np.nan
    with pytest.raises(UnsupportedDataError):
        validate_panel(bad_open, m.close)
    neg = m.close.copy()
    neg[0, 0] = 0.0
    with pytest.raises(UnsupportedDataError):
        validate_panel(m.open, neg)
    with pytest.raises(UnsupportedDataError):
        validate_panel(m.open[:, :3], m.close)
    with pytest.raises(UnsupportedDataError):
        validate_panel(m.open.astype(np.float32), m.close)
