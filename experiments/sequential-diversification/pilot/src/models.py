"""World model (WM), history-blind model, fitted symmetric HMM (C2), a generic
belief-model expectimax planner and fixed rules (H, F, C1).
No law parameters: every probability model here is either fitted from public
tapes or supplied by the caller (the evaluator passes the true law only after freeze)."""
import math
import numpy as np

from .common import (MLP, Adam, WM_SIZES, N_PERIODS, mask_prefix, wm_features, stream)
from .ledger import (HOLD, N_ACTIONS, feasible_mask, trade, apply_returns, event_returns,
                     select)

WM_UPDATES, WM_BATCH, WM_LR, WM_L2, CLIP = 4000, 128, 1e-3, 1e-4, 5.0


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------ world model
def wm_rows(events):
    events = np.asarray(events, dtype=np.int64)
    X, y = [], []
    for t in range(1, N_PERIODS + 1):
        X.append(wm_features(mask_prefix(events, t - 1), t))
        y.append(events[:, t - 1])
    return np.concatenate(X), np.concatenate(y)


def fit_wm(events, s, updates=WM_UPDATES, batch=WM_BATCH):
    X, y = wm_rows(events)
    net = MLP(WM_SIZES, stream(s, "wm_init"))
    opt = Adam(net.params, WM_LR, clip=CLIP)
    rb = stream(s, "wm_batch")
    for _ in range(updates):
        idx = rb.integers(0, len(X), size=batch)
        out, acts = net.forward(X[idx])
        g = softmax(out)
        g[np.arange(batch), y[idx]] -= 1.0
        g /= batch
        grads = net.backward(acts, g)
        for i in range(0, len(grads), 2):
            grads[i] = grads[i] + WM_L2 * net.params[i]
        opt.step(grads)
    return net


def wm_probs(net, prefix, t):
    """p(e_t | prefix) for prefix (n,7) with periods >= t unobserved; t int or (n,)."""
    return softmax(net(wm_features(prefix, t)))


def fit_blind(events):
    c = np.bincount(np.asarray(events).ravel(), minlength=4).astype(float)
    return (c + 1.0) / (c.sum() + 4.0)


# ------------------------------------------------------------ symmetric HMM
class HMMBelief:
    """Two hidden states (A/B), symmetric switch q, emission error eps,
    P(h_1 = A) = 1/2, core sign i.i.d. with P(+) = p_plus.
    Belief b = P(h_t = A | cushions so far)."""

    def __init__(self, q, eps, p_plus):
        self.q, self.eps, self.p_plus = float(q), float(eps), float(p_plus)

    def prior_next(self, b, n_obs):
        if n_obs == 0:
            return 0.5
        return b * (1 - self.q) + (1 - b) * self.q

    def event_probs(self, prior):
        pa = prior * (1 - self.eps) + (1 - prior) * self.eps
        pp = self.p_plus
        return np.array([pa * (1 - pp), pa * pp, (1 - pa) * (1 - pp), (1 - pa) * pp])

    def posterior(self, prior, e):
        if (e >> 1) & 1 == 0:
            num, other = prior * (1 - self.eps), (1 - prior) * self.eps
        else:
            num, other = prior * self.eps, (1 - prior) * (1 - self.eps)
        den = num + other
        return prior if den == 0 else num / den

    def belief(self, events):
        b = None
        for i, e in enumerate(events):
            b = self.posterior(self.prior_next(b, i), int(e))
        return b

    def next_event_probs(self, events):
        return self.event_probs(self.prior_next(self.belief(events), len(events)))


def hmm_estep(cush, q, eps):
    """cush (N,T) 0=A 1=B. Returns loglik, expected switches, expected mismatches."""
    N, T = cush.shape
    E = np.array([[1 - eps, eps], [eps, 1 - eps]])  # E[h, c]
    P = np.array([[1 - q, q], [q, 1 - q]])
    em = E[:, cush].transpose(1, 2, 0)  # (N,T,2)
    alpha = np.zeros((N, T, 2))
    scale = np.zeros((N, T))
    a = 0.5 * em[:, 0]
    scale[:, 0] = a.sum(1)
    alpha[:, 0] = a / scale[:, [0]]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ P) * em[:, t]
        scale[:, t] = a.sum(1)
        alpha[:, t] = a / scale[:, [t]]
    beta = np.ones((N, T, 2))
    for t in range(T - 2, -1, -1):
        b = (em[:, t + 1] * beta[:, t + 1]) @ P.T
        beta[:, t] = b / scale[:, [t + 1]]
    gamma = alpha * beta
    gamma /= gamma.sum(2, keepdims=True)
    sw = 0.0
    for t in range(T - 1):
        xi = alpha[:, t][:, :, None] * P[None] * (em[:, t + 1] * beta[:, t + 1])[:, None, :]
        xi /= xi.sum(axis=(1, 2), keepdims=True)
        sw += xi[:, 0, 1].sum() + xi[:, 1, 0].sum()
    mism = (gamma[:, :, 0] * (cush == 1) + gamma[:, :, 1] * (cush == 0)).sum()
    return float(np.log(scale).sum()), float(sw), float(mism)


def fit_hmm(cush, q0=0.25, eps0=0.25, tol=1e-12, max_iter=10000):
    cush = np.asarray(cush, dtype=np.int64)
    N, T = cush.shape
    q, eps = q0, eps0
    ll_prev, it = -np.inf, 0
    for it in range(1, max_iter + 1):
        ll, sw, mism = hmm_estep(cush, q, eps)
        q, eps = sw / (N * (T - 1)), mism / (N * T)
        if abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    if eps > 0.5:
        eps = 1 - eps
    ll, _, _ = hmm_estep(cush, q, eps)
    return dict(q=q, eps=eps, loglik=ll, iterations=it)


# ------------------------------------------------------------ planner
def plan_q(model, events, book, d, m, myopic=False):
    """Q-values (len 6, -inf masked) of E log W after the episode (or after one period if
    myopic) at decision d in 1..3 given public events (len 3+d) and own book."""
    b = model.belief(events)
    return _plan(model, b, len(events), tuple(float(x) for x in book), d, m, myopic)


def _plan(model, b, n_obs, book, d, m, myopic):
    mask = feasible_mask(book)
    vals = np.full(N_ACTIONS, -np.inf)
    prior = model.prior_next(b, n_obs)
    probs = model.event_probs(prior)
    post = [model.posterior(prior, e) for e in range(4)] if (d < 3 and not myopic) else None
    rets = [event_returns(e, m) for e in range(4)]
    for a in range(N_ACTIONS):
        if not mask[a]:
            continue
        bk, _ = trade(book, a)
        v = 0.0
        for e in range(4):
            p = probs[e]
            if p == 0:
                continue
            nb = apply_returns(bk, rets[e])
            if d == 3 or myopic:
                v += p * math.log(sum(nb))
            else:
                v += p * float(np.max(_plan(model, post[e], n_obs + 1, nb, d + 1, m, False)))
        vals[a] = v
    return vals


def plan_choose(model, events, book, d, m, myopic=False):
    q = plan_q(model, events, book, d, m, myopic)
    return select(q, book, feasible_mask(book))


# ------------------------------------------------------------ fixed rules
def c1_values(events, book, m):
    """C1: P(next cushion A) = (1 + #A in last four completed periods)/6, fair sign,
    exact one-step net log wealth of the whole book."""
    last4 = list(events)[-4:]
    pa = (1 + sum(1 for e in last4 if ((int(e) >> 1) & 1) == 0)) / 6.0
    probs = [pa * 0.5, pa * 0.5, (1 - pa) * 0.5, (1 - pa) * 0.5]
    mask = feasible_mask(book)
    vals = np.full(N_ACTIONS, -np.inf)
    for a in range(N_ACTIONS):
        if mask[a]:
            bk, _ = trade(tuple(book), a)
            vals[a] = sum(p * math.log(sum(apply_returns(bk, event_returns(e, m))))
                          for e, p in enumerate(probs))
    return vals


def choose_c1(events, book, m):
    return select(c1_values(events, book, m), book)


def choose_h(events, book):
    return HOLD


def choose_f(events, book):
    return 3 if feasible_mask(book)[3] else HOLD
