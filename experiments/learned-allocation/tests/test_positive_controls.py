"""Small synthetic positive controls: the learner responds to planted structure.

These are smoke checks of learning plumbing on invented markets, not evidence
about any real market or about world-model value.
"""

from dataclasses import replace

import torch

from learned_allocation.evaluate import evaluate, ew_rebalanced_policy, frozen_actor_policy
from learned_allocation.synthetic import MarketSpec, generate_market
from learned_allocation.train import TrainConfig, train_policy

BASE = TrainConfig(updates=150, batch=32, hidden=16, seed=0, log_every=50)
T_ALL, T_TRAIN = 600, 400


def _run(spec_kw, cfg=BASE):
    X = torch.from_numpy(generate_market(MarketSpec(n_sessions=T_ALL, n_stocks=4, seed=11, **spec_kw)).X)
    res = train_policy(X, T_TRAIN, cfg, "R")
    ev = evaluate(frozen_actor_policy(res.actor), X, T_TRAIN, T_ALL, cfg.lookback, fee_rate=cfg.fee_rate, actor=res.actor)
    return X, ev


def test_positive_drift_learns_to_be_invested():
    _, ev = _run(dict(body_drift=0.003))
    assert ev.mean_exposure > 0.9
    assert ev.ending_value > 10_000


def test_negative_drift_learns_exact_cash():
    _, ev = _run(dict(body_drift=-0.003))
    assert ev.frac_steps_zero_stock >= 0.95
    assert ev.ending_value >= 10_000 - 15


def test_pure_noise_with_high_fee_learns_not_to_trade():
    _, ev = _run(dict(), replace(BASE, fee_rate=0.01))
    assert ev.total_fees < 25.0


def test_planted_cross_sectional_signal_beats_equal_weight():
    X, ev = _run(dict(lag_body_beta=0.4))
    ew = evaluate(ew_rebalanced_policy, X, T_TRAIN, T_ALL, BASE.lookback)
    assert ev.ending_value > ew.ending_value
    assert ev.mean_names_held < 3.0  # concentrates (no cap imposed)


def test_planted_signal_feedback_changes_allocations_vs_unchanged_initial_policy():
    """Fabricated control: training feedback, not just optimizer motion, changes decisions.

    Same seed => same initial actor as the trained arm. The untrained actor is
    near-uniform and ignores the planted lag; after training on the planted
    cross-sectional lag signal (today's body follows yesterday's
    demeaned body), the frozen actor (a) earns more than the unchanged initial
    actor on the later invented sessions and (b) moves weight toward whichever
    stock carries the probe's positive last-session body, for any stock slot.
    """
    from learned_allocation.actor import build_actor, param_hash

    X, ev = _run(dict(lag_body_beta=0.4))
    init = build_actor(BASE.seed, lookback=BASE.lookback, hidden=BASE.hidden, feature_scale=BASE.feature_scale)
    res = train_policy(X, T_TRAIN, BASE, "R")
    assert param_hash(init) == res.init_hash != res.final_hash
    ev0 = evaluate(frozen_actor_policy(init), X, T_TRAIN, T_ALL, BASE.lookback, fee_rate=BASE.fee_rate, actor=init)
    assert ev.ending_value > ev0.ending_value + 500.0

    N = X.shape[1]
    cash = torch.tensor([10_000.0], dtype=torch.float64)
    vals = torch.zeros((1, N), dtype=torch.float64)
    with torch.no_grad():
        for j in range(N):
            win = torch.zeros((1, BASE.lookback, N, 2), dtype=torch.float64)
            win[0, -1, :, 1] = -0.005
            win[0, -1, j, 1] = 0.015
            a_tr = res.actor(win, cash, vals)[0, 2:]
            a_in = init(win, cash, vals)[0, 2:]
            assert int(a_tr.argmax()) == j
            assert float(a_tr[j]) > 0.5
            assert float(a_in.max() - a_in.min()) < 0.05  # initial policy does not respond
