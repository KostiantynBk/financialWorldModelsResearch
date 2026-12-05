"""RL arms R/I/N/X (same all-action actor-critic) and the direct forecaster D.
Consumes only public training tapes, a frozen WM / history-blind p, and the ledger.
PRE_FIT_ADDENDUM.md governs: fixed uniform behaviour anchors shared by all arms; I/N replace
only the next event at the 48 anchor rows of tapes 17-32; D = 12-output direct forecaster of
remaining realised net log wealth under two predeclared causal continuations (HOLD, C1)."""
import hashlib
import time
import numpy as np

from .common import (MLP, Adam, ACTOR_SIZES, CRITIC_SIZES, D_SIZES, WM_SIZES, features,
                     mask_prefix, masked_softmax, stream, N_DEC)
from .ledger import (START_BOOK, N_ACTIONS, HOLD, trade_batch, apply_returns_batch,
                     event_returns_arr, feasible_mask_batch, trade, apply_returns,
                     event_returns, feasible_mask)
from .models import wm_probs, choose_c1

M_ROWS, DRAW_TAPES, N_KEEP, BETA, REWARD_SCALE, LR, CLIP = 96, 32, 16, 0.01, 100.0, 1e-3, 5.0
U_BASE = 4000
CHECKPOINT = 4000
ARMS = {
    "R": dict(branch=None, updates=U_BASE),
    "I": dict(branch="wm", updates=U_BASE),
    "N": dict(branch="blind", updates=U_BASE),
    "X": dict(branch=None, updates=None),  # from x_updates()
}
D_UPDATES, D_BATCH = 2000, 96
CONTINUATIONS = ("HOLD", "C1")          # D output column = c * 6 + action


# ------------------------------------------------------------ compute rule (operation-count proxy)
def flops_counts(P_a, P_c, P_wm, M=M_ROWS, U=U_BASE, wm_updates=4000, wm_batch=128):
    per_row = 6 * P_a + 18 * P_c
    per_update_R = M * per_row
    per_update_I = per_update_R + (M // 2) * 2 * P_wm
    wm_fit = wm_updates * wm_batch * 6 * P_wm
    total_I = U * per_update_I + wm_fit
    U_X = -(-total_I // per_update_R)
    return dict(P_actor=P_a, P_critic=P_c, P_wm=P_wm, per_row=per_row,
                per_update_R=per_update_R, per_update_I=per_update_I, wm_fit=wm_fit,
                total_I=total_I, total_R=U * per_update_R, U_X=int(U_X),
                total_X=int(U_X) * per_update_R,
                formula="FLOPs ~ 2P/forward row + 4P/backward row; per AC row 6P_a+18P_c; "
                        "I adds 48*2*P_wm per update + WM fit 4000*128*6*P_wm; U_X=ceil(I/(96*per_row))")


def compute_rule():
    P = lambda s: MLP(s, np.random.default_rng(0)).n_params()
    return flops_counts(P(ACTOR_SIZES), P(CRITIC_SIZES), P(WM_SIZES))


def x_updates():
    return compute_rule()["U_X"]


def params_digest(nets):
    h = hashlib.sha256()
    for net in nets:
        for p in net.params:
            a = np.ascontiguousarray(p)
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------ fixed behaviour anchors
def inverse_cdf(p, u, mask=None):
    cdf = np.cumsum(p, axis=1)
    if mask is None:
        cdf[:, -1] = 1.0
    else:
        last = N_ACTIONS - 1 - np.argmax(mask[:, ::-1], axis=1)
        cols = np.arange(p.shape[1])[None, :]
        cdf[cols >= last[:, None]] = 1.0
    return np.argmax(cdf > u[:, None], axis=1)


def behaviour_anchors(events, m, idx, u):
    """Policy-independent behaviour: uniform over feasible (deduplicated) actions, rolled along
    the recorded tapes idx with uniforms u (k,3). Books evolve with ACTUAL recorded events.
    Rows in decision-major order (row = (d-1)*k + tape position)."""
    k = len(idx)
    ev = events[idx]
    books = np.tile(np.array(START_BOOK, dtype=float), (k, 1))
    P, B, D, O, A = [], [], [], [], []
    for d in range(1, N_DEC + 1):
        prefix = mask_prefix(ev, 3 + d)
        mask = feasible_mask_batch(books)
        p = mask / mask.sum(1, keepdims=True)
        a = inverse_cdf(p, u[:, d - 1], mask)
        o = ev[:, 3 + d]
        P.append(prefix); B.append(books.copy()); D.append(np.full(k, d)); O.append(o); A.append(a)
        nb, _ = trade_batch(books, a)
        books = apply_returns_batch(nb, event_returns_arr(o, m))
    return dict(prefix=np.concatenate(P), books=np.concatenate(B), d=np.concatenate(D),
                o=np.concatenate(O), a=np.concatenate(A), pos=np.tile(np.arange(k), N_DEC))


def build_rows(arm, events, m, idx, u, ub=None, wm=None, blind_p=None):
    """96 anchor rows shared by all arms. R/X: recorded next events everywhere.
    I/N: rows of tape positions >= 16 (48 rows) get ONE conditional (WM) / blind draw as next
    event, inverse-CDF with shared uniforms ub (48,); the actual outcome there is discarded."""
    anc = behaviour_anchors(events, m, idx, u)
    rows = dict(prefix=anc["prefix"], books=anc["books"], d=anc["d"], o=anc["o"].copy(),
                branch=np.zeros(len(anc["d"]), dtype=bool))
    br = ARMS[arm]["branch"]
    if br is not None:
        sel = np.where(anc["pos"] >= N_KEEP)[0]
        if br == "wm":
            p = wm_probs(wm, anc["prefix"][sel], 4 + anc["d"][sel])
        else:
            p = np.tile(blind_p, (len(sel), 1))
        rows["o"][sel] = inverse_cdf(p, ub)
        rows["branch"][sel] = True
    return rows, anc


def all_action_q(critic, prefix, books, d, o, m):
    """q_a = 100*log(W'/W) + V(s'_a) for every action given next event o (n,); V(terminal)=0.
    Masked -> 0 (never used: masked actions have pi = 0)."""
    n = len(books)
    mask = feasible_mask_batch(books)
    rep_b = np.repeat(books, N_ACTIONS, axis=0)
    rep_a = np.tile(np.arange(N_ACTIONS), n)
    nb, _ = trade_batch(rep_b, rep_a)
    nb = apply_returns_batch(nb, np.repeat(event_returns_arr(o, m), N_ACTIONS, axis=0))
    r = REWARD_SCALE * np.log(nb.sum(1) / rep_b.sum(1))
    v = np.zeros(n * N_ACTIONS)
    rep_d = np.repeat(d, N_ACTIONS)
    nt = rep_d < N_DEC
    if nt.any():
        nprefix = prefix.copy()
        nprefix[np.arange(n), 3 + np.asarray(d)] = o   # reveal period 4+d (slot 3+d)
        rep_p = np.repeat(nprefix, N_ACTIONS, axis=0)
        v[nt] = critic(features(rep_p[nt], nb[nt], rep_d[nt] + 1))[:, 0]
    q = (r + v).reshape(n, N_ACTIONS)
    return np.where(mask, q, 0.0), mask, nb.reshape(n, N_ACTIONS, 3)


def ac_grads(actor, critic, prefix, books, d, o, m, beta=BETA):
    """Surrogate per row: -sum_a pi_a (q_a - ybar) - beta*H(pi), with q AND ybar = sum pi q
    both detached (constants); critic loss 0.5 (V(s) - ybar)^2."""
    X = features(prefix, books, d)
    q, mask, _ = all_action_q(critic, prefix, books, d, o, m)
    logits, acts_a = actor.forward(X)
    pi = masked_softmax(logits, mask)
    ybar = (pi * q).sum(1)                      # detached baseline
    A = np.where(mask, q - ybar[:, None], 0.0)  # detached advantages
    logpi = np.where(mask, np.log(np.where(mask, pi, 1.0)), 0.0)
    H = -(pi * logpi).sum(1)
    n = len(X)
    # d/dz_j of -sum_a pi_a A_a (A const) = -pi_j (A_j - sum_a pi_a A_a)
    pg = -pi * (A - (pi * A).sum(1, keepdims=True))
    ent = beta * pi * (logpi + H[:, None])      # d/dz_j of -beta*H
    dz = np.where(mask, pg + ent, 0.0) / n
    V, acts_c = critic.forward(X)
    dV = (V[:, 0] - ybar)[:, None] / n
    ga = actor.backward(acts_a, dz)
    gc = critic.backward(acts_c, dV)
    return ga, gc, float(H.mean()), float(0.5 * ((V[:, 0] - ybar) ** 2).mean())


def train_arm(arm, events, m, s, wm=None, blind_p=None, updates=None, checkpoint=CHECKPOINT,
              log_every=500):
    cfg = ARMS[arm]
    U = updates if updates is not None else (cfg["updates"] or x_updates())
    actor = MLP(ACTOR_SIZES, stream(s, "actor_init"))
    critic = MLP(CRITIC_SIZES, stream(s, "critic_init"))
    oa, oc = Adam(actor.params, LR, clip=CLIP), Adam(critic.params, LR, clip=CLIP)
    r_idx, r_act, r_br = stream(s, "tape_idx"), stream(s, "action"), stream(s, "branch")
    N = len(events)
    afrac_hist = np.zeros(20, dtype=np.int64)
    books_seen = set()
    n_rec = n_br = 0
    h_anchor, h_out = hashlib.sha256(), hashlib.sha256()
    digests = {}
    trace, ent_tail, cl_tail = [], [], []
    greedy_counts = np.zeros((N_DEC, N_ACTIONS), dtype=np.int64)
    t0 = time.perf_counter()
    for k in range(U):
        idx = r_idx.integers(0, N, size=DRAW_TAPES)
        u = r_act.random((DRAW_TAPES, N_DEC))
        ub = r_br.random(M_ROWS - N_KEEP * N_DEC) if cfg["branch"] else None
        rows, anc = build_rows(arm, events, m, idx, u, ub, wm, blind_p)
        ga, gc, H, cl = ac_grads(actor, critic, rows["prefix"], rows["books"], rows["d"], rows["o"], m)
        oa.step(ga)
        oc.step(gc)
        n_br += int(rows["branch"].sum())
        n_rec += int((~rows["branch"]).sum())
        if k < checkpoint:
            for a in (rows["prefix"], rows["books"], rows["d"], anc["a"]):
                h_anchor.update(np.ascontiguousarray(a).tobytes())
            h_out.update(np.ascontiguousarray(rows["o"]).tobytes())
        if k + 1 == checkpoint:
            digests = dict(anchor_digest_first_checkpoint=h_anchor.hexdigest(),
                           next_event_digest_first_checkpoint=h_out.hexdigest(),
                           params_digest_at_checkpoint=params_digest([actor, critic]),
                           checkpoint=checkpoint)
        af = rows["books"][:, 1] / rows["books"][:, 1:].sum(1)
        afrac_hist += np.bincount(np.minimum((af * 20).astype(int), 19), minlength=20)
        for b in np.round(rows["books"], 12):
            books_seen.add(tuple(b))
        if k >= U - 100:
            ent_tail.append(H); cl_tail.append(cl)
            mask = feasible_mask_batch(rows["books"])
            g = np.where(mask, actor(features(rows["prefix"], rows["books"], rows["d"])), -np.inf).argmax(1)
            for d in range(1, N_DEC + 1):
                greedy_counts[d - 1] += np.bincount(g[rows["d"] == d], minlength=N_ACTIONS)
        if (k + 1) % log_every == 0:
            trace.append(dict(update=k + 1, entropy=H, critic_loss=cl))
    wall = time.perf_counter() - t0
    diag = dict(arm=arm, seed=s, updates=U, rows_per_update=M_ROWS, recorded_rows=n_rec,
                branch_rows=n_br, recorded_tape_draws=U * DRAW_TAPES,
                recorded_outcome_tapes_per_update=DRAW_TAPES if cfg["branch"] is None else N_KEEP,
                wall_seconds=wall, visited_afrac_hist20=afrac_hist.tolist(),
                distinct_anchor_books=len(books_seen), entropy_last100=float(np.mean(ent_tail)),
                critic_loss_last100=float(np.mean(cl_tail)),
                argmax_counts_on_anchors_last100=greedy_counts.tolist(),
                final_params_digest=params_digest([actor, critic]), trace=trace, **digests)
    return actor, critic, diag


# ------------------------------------------------------------ D: direct forecaster
def d_stage_states(events, m):
    """All books reachable on each training tape by any feasible decisions (dedup per tape)."""
    S = {1: [], 2: [], 3: []}
    for n in range(len(events)):
        ev = events[n]
        cur = [tuple(START_BOOK)]
        S[1] += [(n, cur[0])]
        for d in (1, 2):
            nxt, seen = [], set()
            r = event_returns(int(ev[3 + d]), m)
            for b in cur:
                mask = feasible_mask(b)
                for a in range(N_ACTIONS):
                    if mask[a]:
                        nb = apply_returns(trade(b, a)[0], r)
                        key = tuple(round(x, 12) for x in nb)
                        if key not in seen:
                            seen.add(key); nxt.append(nb)
            S[d + 1] += [(n, b) for b in nxt]
            cur = nxt
    return {d: (np.array([t for t, _ in S[d]]), np.array([b for _, b in S[d]], dtype=float)) for d in S}


def realised_to_go(ev, book, d, a, cont, m):
    """100*log(W_T / W_now) on recorded tape ev: action a at decision d, then the causal
    continuation cont ('HOLD' or 'C1', which only sees then-public events) at later decisions."""
    w0 = sum(book)
    b = apply_returns(trade(book, a)[0], event_returns(int(ev[3 + d]), m))
    for dd in range(d + 1, N_DEC + 1):
        act = HOLD if cont == "HOLD" else choose_c1([int(x) for x in ev[:3 + dd]], b, m)
        b = apply_returns(trade(b, act)[0], event_returns(int(ev[3 + dd]), m))
    return REWARD_SCALE * np.log(sum(b) / w0)


def d_targets(events, m, tapes, books, d):
    n = len(books)
    mask = feasible_mask_batch(books)
    Y = np.zeros((n, 2 * N_ACTIONS))
    for i in range(n):
        ev, b = events[tapes[i]], tuple(books[i])
        for c, cont in enumerate(CONTINUATIONS):
            for a in range(N_ACTIONS):
                if mask[i, a]:
                    Y[i, c * N_ACTIONS + a] = realised_to_go(ev, b, d, a, cont, m)
    M2 = np.concatenate([mask, mask], axis=1)
    return features(mask_prefix(events[tapes], 3 + d), books, d), Y, M2


def fit_d(events, m, s, updates=D_UPDATES, batch=D_BATCH):
    t0 = time.perf_counter()
    states = d_stage_states(events, m)
    r_init, r_b = stream(s, "d_init"), stream(s, "d_batch")
    nets, diag = {}, dict(seed=s, stage_rows={}, stage_final_mse={}, continuations=list(CONTINUATIONS))
    for d in (3, 2, 1):
        tapes, books = states[d]
        X, Y, Mk = d_targets(events, m, tapes, books, d)
        net = MLP(D_SIZES, r_init)
        opt = Adam(net.params, LR, clip=CLIP)
        for _ in range(updates):
            i = r_b.integers(0, len(X), size=batch)
            out, acts = net.forward(X[i])
            g = np.where(Mk[i], out - Y[i], 0.0) / batch
            opt.step(net.backward(acts, g))
        full = net(X)
        diag["stage_rows"][str(d)] = int(len(X))
        diag["stage_final_mse"][str(d)] = float((np.where(Mk, full - Y, 0.0) ** 2).sum() / Mk.sum())
        nets[d] = net
    diag["wall_seconds"] = time.perf_counter() - t0
    return nets, diag


def d_action_values(out):
    """D decision values per action: max over the two continuation forecasts (n,6)."""
    return np.maximum(out[:, :N_ACTIONS], out[:, N_ACTIONS:])
