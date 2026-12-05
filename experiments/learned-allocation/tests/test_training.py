from dataclasses import replace

import torch

from learned_allocation.actor import Actor
from learned_allocation.ledger import ledger_step
from learned_allocation.synthetic import MarketSpec, generate_market
from learned_allocation.train import TrainConfig, train_policy
from learned_allocation.world_model import WorldModel, WorldModelConfig

CFG = TrainConfig(updates=15, batch=16, hidden=16, seed=3, log_every=5)
TRAIN_END = 260


def _X():
    return torch.from_numpy(generate_market(MarketSpec(n_sessions=320, n_stocks=4, seed=5, lag_body_beta=0.3)).X)


def _world(X):
    return WorldModel.fit_schedule(X[:TRAIN_END], [120, 200], WorldModelConfig(lookback=5, epochs=40, min_fit_sessions=40))


def test_arms_share_init_anchors_and_budget():
    X = _X()
    r = train_policy(X, TRAIN_END, CFG, "R")
    i = train_policy(X, TRAIN_END, replace(CFG, imagined_fraction=0.5), "I", world=_world(X))
    assert r.init_hash == i.init_hash
    assert r.anchors_sha256 == i.anchors_sha256
    assert r.budget.matched_fields() == i.budget.matched_fields()
    assert i.budget.imagined_steps > 0 and r.budget.imagined_steps == 0
    assert r.final_hash != i.final_hash


def test_zero_imagined_fraction_reproduces_R_bitwise():
    X = _X()
    r = train_policy(X, TRAIN_END, CFG, "R")
    i = train_policy(X, TRAIN_END, CFG, "I", world=_world(X))
    assert r.final_hash == i.final_hash
    assert r.history == i.history


def test_training_never_reads_at_or_after_train_end():
    X = _X()
    X2 = X.clone()
    X2[TRAIN_END:] = float("nan")
    w = _world(X)
    c = replace(CFG, imagined_fraction=0.5)
    a = train_policy(X, TRAIN_END, c, "I", world=w)
    b = train_policy(X2, TRAIN_END, c, "I", world=_world(X2))
    assert a.final_hash == b.final_hash


def test_world_fitted_beyond_train_end_is_rejected():
    X = _X()
    w = WorldModel.fit_schedule(X, [300], WorldModelConfig(lookback=5, epochs=5, min_fit_sessions=40))
    try:
        train_policy(X, TRAIN_END, replace(CFG, imagined_fraction=0.5), "I", world=w)
    except ValueError:
        return
    raise AssertionError("expected rejection")


def test_training_changes_parameters_with_nonzero_gradient():
    X = _X()
    r = train_policy(X, TRAIN_END, CFG, "R")
    assert r.init_hash != r.final_hash


def test_gradient_flows_from_later_pnl_back_through_book_into_earlier_action():
    torch.manual_seed(0)
    actor = Actor(lookback=5, hidden=8)
    for p in actor.parameters():
        torch.nn.init.normal_(p, std=0.5)
    g = torch.Generator().manual_seed(1)
    win = torch.randn(1, 6, 3, 2, generator=g, dtype=torch.float64) * 0.01
    sh = torch.randn(1, 2, 3, 2, generator=g, dtype=torch.float64) * 0.01
    a1 = torch.tensor([[0.1, 0.2, 0.3, 0.25, 0.15]], dtype=torch.float64, requires_grad=True)

    def step2_pnl(detach_book):
        cash, vals = torch.tensor([6000.0], dtype=torch.float64), torch.tensor([[1000.0, 2000.0, 1000.0]], dtype=torch.float64)
        r1 = ledger_step(cash, vals, a1, sh[:, 0, :, 0], sh[:, 0, :, 1])
        c_in, v_in = (r1.cash.detach(), r1.values.detach()) if detach_book else (r1.cash, r1.values)
        a2 = actor(win[:, 1:], c_in, v_in)
        r2 = ledger_step(r1.cash, r1.values, a2, sh[:, 1, :, 0], sh[:, 1, :, 1])
        return (r2.value - r1.value).sum()

    (g_full,) = torch.autograd.grad(step2_pnl(False), a1)
    (g_nofb,) = torch.autograd.grad(step2_pnl(True), a1)
    assert g_full.abs().sum() > 0
    assert not torch.allclose(g_full, g_nofb)  # the actor's own book feedback carries gradient


def test_imagined_rows_scheduled_vs_actual_and_timing_are_recorded():
    X = _X()
    i = train_policy(X, TRAIN_END, replace(CFG, imagined_fraction=0.5), "I", world=_world(X))
    b = i.budget
    assert 0 < b.imagined_rows <= b.scheduled_imagined_rows <= b.rows
    assert b.imagined_steps == b.imagined_rows * (CFG.horizon - CFG.imagine_from_step)
    assert b.scheduled_imagined_steps == b.scheduled_imagined_rows * (CFG.horizon - CFG.imagine_from_step)
    # anchors before the first snapshot cutoff (120) cannot be imagined
    assert b.imagined_rows < b.scheduled_imagined_rows
    assert i.optimizer_seconds > 0 and 0 < i.imagination_seconds < i.optimizer_seconds
    r = train_policy(X, TRAIN_END, CFG, "R")
    assert r.budget.scheduled_imagined_rows == r.budget.imagined_rows == 0 and r.imagination_seconds == 0.0
