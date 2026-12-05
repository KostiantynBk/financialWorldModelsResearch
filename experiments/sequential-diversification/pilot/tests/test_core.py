"""Ledger, encoding, MLP, models and policy-interface tests on fabricated inputs only."""
import itertools
import json
from fractions import Fraction

import numpy as np
import pytest

from src import ledger as L
from src.common import (features, mask_prefix, wm_features, warmup_index, warmup_events, MLP,
                        stream, FEAT_DIM, WM_DIM)
from src.models import HMMBelief, fit_hmm, plan_q, plan_choose, c1_values, fit_blind, fit_wm, wm_probs
from src.policies import save_capsule, load_policy, check_prefix

FR_BOOKS = [(Fraction(1), Fraction(1, 2), Fraction(1, 2)), (Fraction(9, 10), Fraction(3, 5), Fraction(1, 3)),
            (Fraction(11, 10), Fraction(1, 20), Fraction(7, 8)), (Fraction(1), Fraction(0), Fraction(1)),
            (Fraction(13, 10), Fraction(5, 4), Fraction(0))]


# ------------------------------------------------------------------ ledger
@pytest.mark.parametrize("book", FR_BOOKS)
def test_trade_exact_self_financing_and_target(book):
    for k in range(1, 6):
        nb, to = L.trade(book, k)
        S, S2 = book[1] + book[2], nb[1] + nb[2]
        assert nb[0] == book[0]
        assert S - S2 == L.FEE_FR * to                      # fee = 1/1000 of both legs
        assert nb[1] == L.TARGETS_FR[k - 1] * S2            # exact target after fees
        assert (nb[1] - book[1]) * (nb[2] - book[2]) <= 0   # one buy, one sell
    nb, to = L.trade(book, 0)
    assert nb == book and to == 0


def test_trade_hand_value():
    nb, to = L.trade((Fraction(1), Fraction(1, 2), Fraction(1, 2)), 5)
    assert nb[1] == Fraction(1000, 1001) and nb[2] == 0 and to == Fraction(1000, 1001)


def test_float_batch_matches_exact():
    rng = np.random.default_rng(7)
    books = np.column_stack([rng.uniform(.5, 1.5, 200), rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)])
    acts = rng.integers(0, 6, 200)
    out, to = L.trade_batch(books, acts)
    for i in range(200):
        exact, eto = L.trade(tuple(Fraction(float(x)) for x in books[i]), int(acts[i]))
        assert np.allclose(out[i], [float(x) for x in exact], rtol=1e-14, atol=1e-15)
        assert abs(to[i] - float(eto)) < 1e-14
        sc, sto = L.trade(tuple(books[i]), int(acts[i]))
        assert np.allclose(out[i], sc, rtol=1e-15, atol=0)


def test_masking():
    assert L.feasible_mask(L.START_BOOK).tolist() == [True, True, True, False, True, True]
    assert L.feasible_mask((1.0, .25, .75)).tolist() == [True, True, False, True, True, True]
    assert L.feasible_mask((1.0, .3, .7)).all()
    assert L.feasible_mask_batch(np.array([L.START_BOOK, (1.0, .25, .75)])).tolist() == [
        L.feasible_mask(L.START_BOOK).tolist(), L.feasible_mask((1.0, .25, .75)).tolist()]


def test_label_swap_symmetry():
    mirror = {0: 0, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}
    for book, k, e in itertools.product([(1.0, .3, .8), (1.2, .6, .1)], range(6), range(4)):
        sw = (book[0], book[2], book[1])
        nb = L.apply_returns(L.trade(book, k)[0], L.event_returns(e, .07))
        ns = L.apply_returns(L.trade(sw, mirror[k])[0], L.event_returns(e ^ 2, .07))
        assert np.allclose([nb[0], nb[1], nb[2]], [ns[0], ns[2], ns[1]], rtol=1e-15)


def test_event_returns_encoding():
    assert L.event_returns(0, .1) == (-.1, .1, -.1)   # sign -, cushion A: A moves opposite to core
    assert L.event_returns(1, .1) == (.1, -.1, .1)
    assert L.event_returns(2, .1) == (-.1, -.1, .1)   # cushion B
    assert L.event_returns(3, .1) == (.1, .1, -.1)
    assert np.allclose(L.event_returns_arr(np.arange(4), .1), [L.event_returns(e, .1) for e in range(4)])


def test_tie_rule():
    b = L.START_BOOK
    assert L.select([0, 0, 0, -np.inf, 0, 0], b) == 0
    assert L.select([0, 1, 1 + 1e-15, -np.inf, 1, 1], b) == 2    # 1/4 and 3/4: equal turnover -> smaller f
    assert L.select([0, 1, 0.5, -np.inf, 1, 0.9], b) == 4        # 0 and 3/4 tie: 3/4 lower turnover
    assert L.select([0, 0.2, 0.1, -np.inf, 0.1, 0.2], b) == 1    # 0 and 1 tie: same turnover, |f-1/2| same -> smaller f


# ------------------------------------------------------------------ encoding / MLP / streams
def test_features_and_no_future():
    ev = np.array([[0, 1, 2, 3, 1, 2, 0]])
    for d in (1, 2, 3):
        p = mask_prefix(ev, 3 + d)
        X = features(p, [L.START_BOOK], d)
        assert X.shape == (1, FEAT_DIM)
        assert np.all(X[0, 3 * (3 + d):21] == 0)
        assert X[0, 23 + d - 1] == 1 and X[0, 23:26].sum() == 1
        ev2 = ev.copy(); ev2[0, 3 + d:] = 3 - ev2[0, 3 + d:]
        assert np.array_equal(X, features(mask_prefix(ev2, 3 + d), [L.START_BOOK], d))
    assert wm_features(mask_prefix(ev, 2), 3).shape == (1, WM_DIM)
    assert features(mask_prefix(ev, 4), [L.START_BOOK], 1)[0, 21:23].tolist() == [0.0, 0.0]


def test_warmup_index_roundtrip():
    for w in range(256):
        assert warmup_index(np.array(warmup_events(w))) == w


def test_mlp_gradient():
    rng = np.random.default_rng(3)
    net = MLP((5, 4, 3, 2), rng, zero_last=False)
    X = rng.normal(size=(7, 5)); G = rng.normal(size=(7, 2))
    out, acts = net.forward(X)
    grads = net.backward(acts, G)
    for pi, p in enumerate(net.params):
        idx = tuple(rng.integers(0, s) for s in p.shape)
        old = p[idx]; p[idx] = old + 1e-6; up = (net(X) * G).sum()
        p[idx] = old - 1e-6; dn = (net(X) * G).sum(); p[idx] = old
        assert abs((up - dn) / 2e-6 - grads[pi][idx]) < 1e-6


def test_streams_reproducible_and_distinct():
    assert np.array_equal(stream(0, "tape_idx").random(5), stream(0, "tape_idx").random(5))
    assert not np.array_equal(stream(0, "tape_idx").random(5), stream(1, "tape_idx").random(5))
    assert not np.array_equal(stream(0, "tape_idx").random(5), stream(0, "action").random(5))


# ------------------------------------------------------------------ models
def _hmm_sample(n, q, eps, seed):
    rng = np.random.default_rng(seed)
    h = np.zeros((n, 7), int); h[:, 0] = rng.random(n) < .5
    for t in range(1, 7):
        h[:, t] = np.where(rng.random(n) < q, 1 - h[:, t - 1], h[:, t - 1])
    return np.where(rng.random((n, 7)) < eps, 1 - h, h)


def test_hmm_em_recovers_fabricated_params():
    fit = fit_hmm(_hmm_sample(6000, .2, .15, 11))
    assert abs(fit["q"] - .2) < .03 and abs(fit["eps"] - .15) < .03 and fit["eps"] <= .5


def test_hmm_belief_matches_bruteforce():
    m = HMMBelief(.27, .18, .5)
    rng = np.random.default_rng(5)
    for _ in range(20):
        ev = rng.integers(0, 4, rng.integers(1, 7)).tolist()
        c = [(e >> 1) & 1 for e in ev]
        num = den = 0.0
        T = len(c)
        for hs in itertools.product((0, 1), repeat=T + 1):
            p = .5
            for t in range(1, T + 1):
                p *= (.27 if hs[t] != hs[t - 1] else .73)
            for t in range(T):
                p *= (.82 if c[t] == hs[t] else .18)
            den += p
            num += p * (.82 if hs[T] == 0 else .18)  # next cushion A
        pa = m.next_event_probs(ev)
        assert abs(pa[0] + pa[1] - num / den) < 1e-12
        assert abs(pa.sum() - 1) < 1e-14


def test_planner_controls():
    known = HMMBelief(0.0, 0.0, .5)                      # fabricated: cushion always = identity
    assert plan_choose(known, [0, 0, 0, 0, 0, 0], L.START_BOOK, 3, .1) == 5   # hedge fully into A
    assert plan_choose(known, [2, 2, 2, 2, 2, 2], L.START_BOOK, 3, .1) == 1   # into B
    flat = HMMBelief(.3, .5, .5)                         # uninformative cushion
    assert plan_choose(flat, [0, 2, 1, 3, 0, 1], L.START_BOOK, 3, .1) == 0     # symmetric -> HOLD
    m = HMMBelief(.2, .25, .5)
    q3 = plan_q(m, [0, 1, 0, 0], L.START_BOOK, 1, .07)
    q1 = plan_q(m, [0, 1, 0, 0], L.START_BOOK, 1, .07, myopic=True)
    assert np.isinf(q3[3]) and np.isinf(q1[3])


def test_c1_counts():
    v = c1_values([3, 0, 1, 0, 1], L.START_BOOK, .1)    # last four all A -> pA = 5/6
    exp = np.full(6, -np.inf)
    for k in (0, 1, 2, 4, 5):
        bk, _ = L.trade(L.START_BOOK, k)
        exp[k] = sum(p * np.log(sum(L.apply_returns(bk, L.event_returns(e, .1))))
                     for e, p in zip(range(4), [5 / 12, 5 / 12, 1 / 12, 1 / 12]))
    assert np.allclose(v[[0, 1, 2, 4, 5]], exp[[0, 1, 2, 4, 5]], rtol=0, atol=1e-15)
    assert L.select(v, L.START_BOOK) == int(np.argmax(exp)) == 4   # log-optimal partial tilt 3/4


def test_blind_and_wm_smoke():
    ev = np.ones((32, 7), int)
    assert np.allclose(fit_blind(ev), np.array([1, 225, 1, 1]) / 228)
    net = fit_wm(ev, 0, updates=300)
    p = wm_probs(net, mask_prefix(ev[:2], 3), 4)
    assert p[0, 1] > .9 and np.allclose(p.sum(1), 1)


# ------------------------------------------------------------------ policy interface
def test_capsule_roundtrip_and_integrity(tmp_path):
    actor = MLP((26, 32, 32, 6), np.random.default_rng(1), zero_last=False)
    critic = MLP((26, 32, 32, 1), np.random.default_rng(2))
    save_capsule(tmp_path / "A", dict(type="actor", magnitude=.07),
                 {**actor.to_npz_dict("actor_"), **critic.to_npz_dict("critic_")})
    pol = load_policy(tmp_path / "A")
    p = np.array([[0, 1, 2, 3, -1, -1, -1]])
    assert pol.choose([0, 1, 2, 3], L.START_BOOK, 1) == pol.choose_batch(p, [L.START_BOOK], 1)[0]
    with pytest.raises(ValueError):
        check_prefix(np.array([[0, 1, 2, 3, 1, -1, -1]]), 1)   # future slot present
    cfg = json.loads((tmp_path / "A" / "config.json").read_text())
    cfg["weights_sha256"] = "0" * 64
    (tmp_path / "A" / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_policy(tmp_path / "A")
    save_capsule(tmp_path / "H", dict(type="H", magnitude=.07))
    save_capsule(tmp_path / "F", dict(type="F", magnitude=.07))
    assert load_policy(tmp_path / "H").choose([0, 0, 0, 0, 1], (1, .2, .8), 2) == 0
    assert load_policy(tmp_path / "F").choose([0, 0, 0, 0, 1], (1, .2, .8), 2) == 3
    assert load_policy(tmp_path / "F").choose([0, 0, 0, 0], L.START_BOOK, 1) == 0
