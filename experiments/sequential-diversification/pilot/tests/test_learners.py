"""RL/D mechanics on fabricated tapes only (PRE_FIT_ADDENDUM gates)."""
import numpy as np

from src import learners as Lr
from src.common import MLP, Adam, ACTOR_SIZES, CRITIC_SIZES, stream, mask_prefix, features, masked_softmax
from src.ledger import START_BOOK, trade, apply_returns, event_returns, feasible_mask_batch, HOLD
from src.models import fit_blind, fit_wm, choose_c1
from src.policies import Policy
from conftest import fab_events

M = 0.07


def test_compute_rule_frozen_numbers():
    c = Lr.compute_rule()
    assert (c["P_actor"], c["P_critic"], c["P_wm"]) == (2118, 1953, 6276)
    assert c["per_row"] == 47862 and c["total_I"] == 40068864000 and c["U_X"] == 8721
    assert Lr.x_updates() == 8721


def test_same_base_weights_across_arms():
    a1, a2 = MLP(ACTOR_SIZES, stream(0, "actor_init")), MLP(ACTOR_SIZES, stream(0, "actor_init"))
    assert all(np.array_equal(p, q) for p, q in zip(a1.params, a2.params))
    assert not np.array_equal(MLP(ACTOR_SIZES, stream(1, "actor_init")).params[0], a1.params[0])


def test_shared_anchor_rows_and_branch_replacement():
    ev, _ = fab_events(64)
    wm, blind = fit_wm(ev, 0, updates=20), fit_blind(ev)
    idx = np.arange(32) * 2
    u = np.linspace(.01, .99, 96).reshape(32, 3)
    ub = np.linspace(.02, .98, 48)
    rows = {a: Lr.build_rows(a, ev, M, idx, u, ub, wm, blind) for a in "RIXN"}
    rR, anc = rows["R"]
    assert len(rR["d"]) == 96 and not rR["branch"].any()
    for a in "IXN":
        r = rows[a][0]
        assert len(r["d"]) == 96
        for k in ("prefix", "books", "d"):
            assert np.array_equal(r[k], rR[k])               # same 96 distinct anchor slots
        assert np.array_equal(rows[a][1]["a"], anc["a"])     # same behaviour actions
    for a in "IN":
        r = rows[a][0]
        keep = anc["pos"] < 16
        assert r["branch"].sum() == 48 and np.array_equal(r["branch"], ~keep)
        assert np.array_equal(r["o"][keep], rR["o"][keep])   # first 16 tapes: recorded next events
    # anchors evolve with actual recorded events (also for replaced rows) and never hold the next event
    for i in range(96):
        assert (rR["prefix"][i, 3 + rR["d"][i]:] == -1).all()
        assert rR["o"][i] == ev[idx[anc["pos"][i]], 3 + rR["d"][i]]
    # replaced draws: the actual outcome cannot influence them (change it, draws unchanged)
    ev2 = ev.copy()
    ev2[idx[16:], 4:] = 3 - ev2[idx[16:], 4:]
    rI2 = Lr.build_rows("I", ev2, M, idx, u, ub, wm, blind)[0]
    d1 = (anc["pos"] >= 16) & (anc["d"] == 1)
    assert np.array_equal(rI2["o"][d1], rows["I"][0]["o"][d1])


def test_behaviour_is_uniform_over_feasible_and_policy_independent():
    ev, _ = fab_events(4000, seed=9)
    u = np.random.default_rng(1).random((4000, 3))
    anc = Lr.behaviour_anchors(ev, M, np.arange(4000), u)
    a1 = anc["a"][anc["d"] == 1]
    freq = np.bincount(a1, minlength=6) / len(a1)
    assert freq[3] == 0 and np.allclose(freq[[0, 1, 2, 4, 5]], .2, atol=.02)   # 1/2 masked at start


def test_rollout_no_peek():
    ev, _ = fab_events(16)
    u = np.full((16, 3), .37)
    a = Lr.behaviour_anchors(ev, M, np.arange(16), u)
    ev2 = ev.copy()
    ev2[:, 6] = 3 - ev2[:, 6]        # alter only period 7
    b = Lr.behaviour_anchors(ev2, M, np.arange(16), u)
    assert np.array_equal(a["a"], b["a"]) and np.allclose(a["books"], b["books"])
    assert np.array_equal(a["prefix"], b["prefix"])


def _rows(ev, n=8, seed=4):
    rng = np.random.default_rng(seed)
    return Lr.build_rows("R", ev, M, np.arange(n), rng.random((n, 3)))[0]


def test_actor_gradient_detached_baseline_numeric():
    ev, _ = fab_events(8)
    rng = np.random.default_rng(4)
    actor = MLP(ACTOR_SIZES, rng, zero_last=False)
    critic = MLP(CRITIC_SIZES, rng, zero_last=False)
    rows = _rows(ev)
    args = (rows["prefix"], rows["books"], rows["d"], rows["o"], M)
    ga, _, _, _ = Lr.ac_grads(actor, critic, *args)
    q, mask, _ = Lr.all_action_q(critic, *args)
    X = features(rows["prefix"], rows["books"], rows["d"])
    ybar0 = (masked_softmax(actor(X), mask) * q).sum(1, keepdims=True)   # frozen constant

    def surrogate():
        pi = masked_softmax(actor(X), mask)
        lp = np.where(mask, np.log(np.where(mask, pi, 1)), 0)
        return float((-(pi * np.where(mask, q - ybar0, 0)).sum(1) + Lr.BETA * (pi * lp).sum(1)).mean())

    for pi_, p in enumerate(actor.params):
        idx = tuple(rng.integers(0, s) for s in p.shape)
        old = p[idx]
        p[idx] = old + 1e-6; up = surrogate()
        p[idx] = old - 1e-6; dn = surrogate()
        p[idx] = old
        assert abs((up - dn) / 2e-6 - ga[pi_][idx]) < 1e-6
        assert np.abs(ga[pi_]).sum() > 0                    # actor signal not cancelled


def test_favoured_action_probability_increases_from_uniform():
    # fabricated: next event (+, cushion A) at decision 3 -> target A=0 (action 1) has the highest q
    ev = np.ones((4, 7), dtype=np.int64)
    rows = Lr.build_rows("R", ev, M, np.arange(4), np.full((4, 3), .1))[0]
    sel = rows["d"] == 3
    args = (rows["prefix"][sel], rows["books"][sel], rows["d"][sel], rows["o"][sel], M)
    actor = MLP(ACTOR_SIZES, stream(0, "actor_init"))     # zero last layer -> uniform
    critic = MLP(CRITIC_SIZES, stream(0, "critic_init"))
    X = features(*args[:3])
    mask = feasible_mask_batch(args[1])
    pi0 = masked_softmax(actor(X), mask)
    assert np.allclose(pi0[mask], (1 / mask.sum(1, keepdims=True) * np.ones_like(pi0))[mask])
    q, _, _ = Lr.all_action_q(critic, *args)
    best = np.where(mask, q, -np.inf).argmax(1)
    oa = Adam(actor.params, Lr.LR, clip=Lr.CLIP)
    ga, _, _, _ = Lr.ac_grads(actor, critic, *args)
    oa.step(ga)
    pi1 = masked_softmax(actor(X), mask)
    r = np.arange(len(X))
    assert (best == 1).all() and (pi1[r, best] > pi0[r, best]).all()


def test_terminal_value_zero_and_masks():
    ev, _ = fab_events(8)
    rows = _rows(ev)
    critic = MLP(CRITIC_SIZES, np.random.default_rng(2), zero_last=False)   # non-zero V
    zero = MLP(CRITIC_SIZES, stream(0, "critic_init"))                       # V == 0
    args = (rows["prefix"], rows["books"], rows["d"], rows["o"], M)
    q1, mask, _ = Lr.all_action_q(critic, *args)
    q0, _, _ = Lr.all_action_q(zero, *args)
    t3 = rows["d"] == 3
    assert np.array_equal(q1[t3], q0[t3])                  # terminal: no bootstrap
    assert not np.array_equal(q1[~t3], q0[~t3])            # non-terminal: bootstraps
    for i in np.where(t3)[0]:
        for k in range(6):
            if mask[i, k]:
                b = apply_returns(trade(tuple(rows["books"][i]), k)[0], event_returns(int(rows["o"][i]), M))
                assert abs(q0[i, k] - 100 * np.log(sum(b) / rows["books"][i].sum())) < 1e-12
    actor, _, _ = Lr.train_arm("R", ev, M, 0, updates=30)
    pi = masked_softmax(actor(features(*args[:3])), mask)
    assert (pi[~mask] == 0).all() and (~mask).any()
    pol = Policy(dict(type="actor"), actor.to_npz_dict("actor_"))
    for d in (1, 2, 3):
        s = rows["d"] == d
        a = pol.choose_batch(rows["prefix"][s], rows["books"][s], d)
        assert mask[s][np.arange(s.sum()), a].all()


def test_r_x_checkpoint_digests_match_and_anchor_digests_shared():
    ev, _ = fab_events(64)
    wm, blind = fit_wm(ev, 0, updates=10), fit_blind(ev)
    _, _, dR = Lr.train_arm("R", ev, M, 0, updates=5, checkpoint=5)
    _, _, dX = Lr.train_arm("X", ev, M, 0, updates=8, checkpoint=5)
    _, _, dI = Lr.train_arm("I", ev, M, 0, wm=wm, updates=5, checkpoint=5)
    _, _, dN = Lr.train_arm("N", ev, M, 0, blind_p=blind, updates=5, checkpoint=5)
    assert dR["params_digest_at_checkpoint"] == dX["params_digest_at_checkpoint"] == dR["final_params_digest"]
    assert dX["final_params_digest"] != dR["final_params_digest"]
    assert dR["anchor_digest_first_checkpoint"] == dX["anchor_digest_first_checkpoint"] \
        == dI["anchor_digest_first_checkpoint"] == dN["anchor_digest_first_checkpoint"]
    assert dR["next_event_digest_first_checkpoint"] == dX["next_event_digest_first_checkpoint"]
    assert dI["next_event_digest_first_checkpoint"] != dR["next_event_digest_first_checkpoint"]
    assert dI["branch_rows"] == 5 * 48 and dI["recorded_rows"] == 5 * 48 and dR["recorded_rows"] == 5 * 96


def test_d_targets_two_causal_continuations():
    ev, _ = fab_events(3)
    X, Y, Mk = Lr.d_targets(ev, M, np.array([0]), np.array([START_BOOK]), 1)
    assert X.shape == (1, 26) and Y.shape == (1, 12) and Mk[0].tolist() == [True, True, True, False, True, True] * 2
    e = ev[0]
    for a in (0, 1, 5):
        b = apply_returns(trade(START_BOOK, a)[0], event_returns(int(e[4]), M))
        bh, bc = b, b
        for dd in (2, 3):
            bh = apply_returns(bh, event_returns(int(e[3 + dd]), M))
            act = choose_c1([int(x) for x in e[:3 + dd]], bc, M)
            bc = apply_returns(trade(bc, act)[0], event_returns(int(e[3 + dd]), M))
        assert abs(Y[0, a] - 100 * np.log(sum(bh) / 2)) < 1e-12
        assert abs(Y[0, 6 + a] - 100 * np.log(sum(bc) / 2)) < 1e-12
    X3, Y3, _ = Lr.d_targets(ev, M, np.array([0]), np.array([START_BOOK]), 3)
    assert np.array_equal(Y3[0, :6], Y3[0, 6:])            # last decision: continuations identical


def test_positive_control_rl_and_d():
    """Fabricated deterministic world: every period is (+, cushion A) -> B always +m, A always -m.
    Both the RL actor and D should learn target A = 0 (action 1)."""
    ev = np.ones((64, 7), dtype=np.int64)
    actor, _, diag = Lr.train_arm("R", ev, M, 0, updates=400)
    pol = Policy(dict(type="actor"), actor.to_npz_dict("actor_"))
    p = mask_prefix(ev[:1], 4)
    assert pol.choose_batch(p, [START_BOOK], 1)[0] == 1
    nets, _ = Lr.fit_d(ev, M, 0, updates=400)
    arrays = {}
    for d, n in nets.items():
        arrays.update(n.to_npz_dict(f"d{d}_"))
    assert Policy(dict(type="D"), arrays).choose_batch(p, [START_BOOK], 1)[0] == 1
    assert diag["recorded_rows"] == 400 * 96 and diag["branch_rows"] == 0


def test_d_stage_state_counts():
    ev, _ = fab_events(3)
    S = Lr.d_stage_states(ev, M)
    assert len(S[1][0]) == 3 and len(S[2][0]) == 15     # 5 feasible actions at the 50/50 start
    assert 3 * 15 <= len(S[3][0]) <= 3 * 5 * 6
