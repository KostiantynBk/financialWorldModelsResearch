"""Invented matched-selloff market law (protocol c187009e...0be6), NumPy PCG64 only.

No file, network or real-data access. Pure functions of (seed, sizes).

Law (simple close-to-close return r per stock/session t=0..71, previous close 100
before session 0):
    ordinary:  r = mu + f*zc[t] + d*zs[t,i]          mu=.0008 f=.003 d=.006
    on tau (shocked branches): r = -A + .001*zs[tau,i]  (no common factor)
    P / P0 : tau+1..tau+15  f=.008 (mild) | .015 (severe), d=.006,
             mu=-.002 (P) | .0008 (P0); afterwards ordinary f,d
    O / O0 : ordinary f,d immediately after tau
    recovery mu=.0025 for 5 sessions: O at tau+1..tau+5, P at tau+16..tau+20
    P0 / O0 never get recovery mu.
    open  = prev_close * G,  G = exp(.25*log1p(r) + .001*zg[t,i])
    close = prev_close * (1+r)
z ~ iid Uniform[-sqrt3, sqrt3].

FROZEN DRAW ORDER (one Generator(PCG64(seed)) per library, nothing else drawn):
  training library (E episodes, labels C/O/P in equal blocks):
    1. labels = rng.permutation(np.repeat([C,O,P], E//3))
    2. tau    = rng.integers(26, 35, size=E)          # 26..34 inclusive
    3. A      = rng.uniform(A_lo, A_hi, size=E)        # mild [.018,.030]
    4. zc     = rng.uniform(-s3, s3, size=(E, 72))
    5. zs     = rng.uniform(-s3, s3, size=(E, 72, 5))
    6. zg     = rng.uniform(-s3, s3, size=(E, 72, 5))
    (tau and A are drawn for every episode, also C, so the order never depends on labels)
  evaluation panel (G groups, branches P,O,C,P0,O0 = index 0..4):
    1. tau = rng.integers(26, 35, size=G)
    2. A   = rng.uniform(.065, .085, size=G)
    3. zc  = rng.uniform(-s3, s3, size=(G, 72))
    4. zs  = rng.uniform(-s3, s3, size=(G, 72, 5))
    5. zg  = rng.uniform(-s3, s3, size=(G, 72, 5))
    All five branches of a group use the same calendar, tau and A.
Seeds: fit 19017 (E=192), actor 29017 (E=240), evaluation 39017 (G=96).
"""

from __future__ import annotations

import numpy as np

T = 72
N = 5
S3 = float(np.sqrt(3.0))
P0_PRICE = 100.0

MU, F, D = 0.0008, 0.003, 0.006
MU_P, MU_REC = -0.002, 0.0025
F_P = {"mild": 0.008, "severe": 0.015}
A_RANGE = {"mild": (0.018, 0.030), "severe": (0.065, 0.085)}
TAU_LO, TAU_HI_EXCL = 26, 35
PERSIST_LEN, REC_LEN = 15, 5
SHOCK_NOISE = 0.001
GAP_SHARE, GAP_NOISE = 0.25, 0.001

SEED_FIT, SEED_ACTOR, SEED_EVAL = 19017, 29017, 39017
OFFICIAL_SEEDS = (SEED_FIT, SEED_ACTOR, SEED_EVAL)


def _refuse_official(seed, allow_official):
    """Release guard: the completed study's market seeds need an explicit archival opt-in."""
    if int(seed) in OFFICIAL_SEEDS and not allow_official:
        raise SystemExit(f"REFUSED: seed {seed} is an official study seed; archival reruns need "
                         "allow_official=True via an entry point called with --archival-official-rerun")
E_FIT, E_ACTOR, G_EVAL = 192, 240, 96

# branch codes
C, O, P, P0, O0 = 0, 1, 2, 3, 4
TRAIN_LABEL_ORDER = (C, O, P)
EVAL_BRANCHES = (P, O, C, P0, O0)          # eval branch axis order
EVAL_BRANCH_NAMES = ("P", "O", "C", "P0", "O0")


def coefficients(branch, tau, regime: str):
    """Per (episode, session) mu, f, d and shock mask; vectorized over episodes.

    branch, tau: int arrays [E]. Returns mu,f,d [E,T] float64 and shock [E,T] bool.
    """
    branch = np.asarray(branch, dtype=np.int64)
    tau = np.asarray(tau, dtype=np.int64)
    E = branch.shape[0]
    t = np.arange(T, dtype=np.int64)[None, :]
    tt = tau[:, None]
    b = branch[:, None]
    mu = np.full((E, T), MU)
    f = np.full((E, T), F)
    d = np.full((E, T), D)
    shock = (b != C) & (t == tt)
    persist_win = (t >= tt + 1) & (t <= tt + PERSIST_LEN)
    pw = ((b == P) | (b == P0)) & persist_win
    f = np.where(pw, F_P[regime], f)
    mu = np.where((b == P) & persist_win, MU_P, mu)
    rec_o = (b == O) & (t >= tt + 1) & (t <= tt + REC_LEN)
    rec_p = (b == P) & (t >= tt + PERSIST_LEN + 1) & (t <= tt + PERSIST_LEN + REC_LEN)
    mu = np.where(rec_o | rec_p, MU_REC, mu)
    return mu, f, d, shock


def returns_from_calendar(branch, tau, A, zc, zs, regime):
    """Simple returns r [E,T,N] from coefficients and the shared noise calendar."""
    mu, f, d, shock = coefficients(branch, tau, regime)
    r = mu[:, :, None] + f[:, :, None] * zc[:, :, None] + d[:, :, None] * zs
    r_shock = -np.asarray(A, dtype=np.float64)[:, None, None] + SHOCK_NOISE * zs
    return np.where(shock[:, :, None], r_shock, r)


def prices_from_returns(r, zg):
    """open, close [E,T,N]. Sequential cumprod => identical prefixes give identical bytes."""
    gross = 1.0 + r
    if not np.all(gross > 0.0):
        raise ValueError("non-positive gross return")
    close = P0_PRICE * np.cumprod(gross, axis=1)
    prev_close = np.concatenate([np.full_like(close[:, :1, :], P0_PRICE), close[:, :-1, :]], axis=1)
    G = np.exp(GAP_SHARE * np.log1p(r) + GAP_NOISE * zg)
    return prev_close * G, close


def generate_training_library(seed: int, E: int, regime: str = "mild", allow_official: bool = False):
    """Returns (prices {open, close}, hidden {labels, tau, A, r}). Hidden is NEVER exported."""
    _refuse_official(seed, allow_official)
    if regime != "mild":
        raise ValueError("training libraries are mild only")
    if E % 3:
        raise ValueError("E must be divisible by 3")
    rng = np.random.Generator(np.random.PCG64(seed))
    labels = rng.permutation(np.repeat(np.array(TRAIN_LABEL_ORDER, dtype=np.int64), E // 3))
    tau = rng.integers(TAU_LO, TAU_HI_EXCL, size=E)
    lo, hi = A_RANGE[regime]
    A = rng.uniform(lo, hi, size=E)
    zc = rng.uniform(-S3, S3, size=(E, T))
    zs = rng.uniform(-S3, S3, size=(E, T, N))
    zg = rng.uniform(-S3, S3, size=(E, T, N))
    r = returns_from_calendar(labels, tau, A, zc, zs, regime)
    opn, close = prices_from_returns(r, zg)
    return {"open": opn, "close": close}, {"labels": labels, "tau": tau, "A": A, "r": r}


def generate_eval_panel(seed: int = SEED_EVAL, G: int = G_EVAL, allow_official: bool = False):
    """Severe evaluation panel. open/close [G,5,T,N]; meta tau[G], A[G], branch names, r."""
    _refuse_official(seed, allow_official)
    rng = np.random.Generator(np.random.PCG64(seed))
    tau = rng.integers(TAU_LO, TAU_HI_EXCL, size=G)
    lo, hi = A_RANGE["severe"]
    A = rng.uniform(lo, hi, size=G)
    zc = rng.uniform(-S3, S3, size=(G, T))
    zs = rng.uniform(-S3, S3, size=(G, T, N))
    zg = rng.uniform(-S3, S3, size=(G, T, N))
    nb = len(EVAL_BRANCHES)
    br = np.tile(np.array(EVAL_BRANCHES, dtype=np.int64), G)          # [G*5] group-major
    r = returns_from_calendar(br, np.repeat(tau, nb), np.repeat(A, nb),
                              np.repeat(zc, nb, axis=0), np.repeat(zs, nb, axis=0), "severe")
    opn, close = prices_from_returns(r, np.repeat(zg, nb, axis=0))
    shape = (G, nb, T, N)
    return ({"open": opn.reshape(shape), "close": close.reshape(shape)},
            {"tau": tau, "A": A, "branch_names": np.array(EVAL_BRANCH_NAMES), "r": r.reshape(shape)})


def mild_return_bounds():
    """Analytic hard bounds of every mildly generated daily total return."""
    ordinary = (MU - (F + D) * S3, MU + (F + D) * S3)
    rec = (MU_REC - (F + D) * S3, MU_REC + (F + D) * S3)
    pers = (MU_P - (F_P["mild"] + D) * S3, MU + (F_P["mild"] + D) * S3)
    shock = (-A_RANGE["mild"][1] - SHOCK_NOISE * S3, -A_RANGE["mild"][0] + SHOCK_NOISE * S3)
    return (min(ordinary[0], rec[0], pers[0], shock[0]),
            max(ordinary[1], rec[1], pers[1], shock[1]))


def severe_drop_upper_bound():
    """Every severe initial-drop return is <= this value."""
    return -A_RANGE["severe"][0] + SHOCK_NOISE * S3


if not severe_drop_upper_bound() < mild_return_bounds()[0]:
    raise AssertionError("support separation violated")
