"""Exact SDB ledger (no law parameters). Dollar books (core, A, B).

Action codes: 0 = HOLD (drift, no fee); k = 1..5 -> target A fraction
TARGETS[k-1] of the satellite *after fees*. Fee FEE per leg notional,
self-financed inside the satellite. Core never trades.
"""
from fractions import Fraction
import math
import numpy as np

FEE = 0.001
FEE_FR = Fraction(1, 1000)
TARGETS = (0.0, 0.25, 0.5, 0.75, 1.0)
TARGETS_FR = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))
TARGET_ARR = np.array([np.nan, 0.0, 0.25, 0.5, 0.75, 1.0])
N_ACTIONS = 6
HOLD = 0
START_BOOK = (1.0, 0.5, 0.5)
MASK_TOL = 1e-12      # duplicate-HOLD masking, relative to satellite value
TIE_TOL = 1e-14       # value ties (natural-log units / logits)
TURNOVER_TOL = 1e-12  # turnover equality inside the tie rule


def trade(book, action):
    """Scalar exact trade. Works with floats or Fractions. Returns (book', turnover)."""
    core, a, b = book
    if action == HOLD:
        return (core, a, b), 0 * a
    exact = isinstance(a, Fraction)
    f = TARGETS_FR[action - 1] if exact else TARGETS[action - 1]
    phi = FEE_FR if exact else FEE
    S = a + b
    x = (S - phi * (b - a)) / (1 + phi * (2 * f - 1))   # buy A, sell B
    if not f * x >= a:
        x = (S - phi * (a - b)) / (1 + phi * (1 - 2 * f))  # sell A, buy B
    na, nb = f * x, (1 - f) * x
    return (core, na, nb), abs(na - a) + abs(nb - b)


def trade_batch(books, actions):
    """Vectorised float trade. books (n,3), actions (n,) int. Returns (books', turnover)."""
    books = np.asarray(books, dtype=float)
    actions = np.asarray(actions)
    core, a, b = books[:, 0], books[:, 1], books[:, 2]
    S = a + b
    hold = actions == HOLD
    f = np.where(hold, 0.5, TARGET_ARR[np.where(hold, 3, actions)])
    x_buy = (S - FEE * (b - a)) / (1 + FEE * (2 * f - 1))
    x_sell = (S - FEE * (a - b)) / (1 + FEE * (1 - 2 * f))
    x = np.where(f * x_buy >= a, x_buy, x_sell)
    na = np.where(hold, a, f * x)
    nb = np.where(hold, b, (1 - f) * x)
    out = np.stack([core, na, nb], axis=1)
    turnover = np.where(hold, 0.0, np.abs(na - a) + np.abs(nb - b))
    return out, turnover


def feasible_mask(book):
    _, a, b = book
    S = a + b
    m = [True]
    for f in TARGETS:
        m.append(not abs(a - f * S) <= MASK_TOL * S)
    return np.array(m)


def feasible_mask_batch(books):
    books = np.asarray(books, dtype=float)
    a, S = books[:, 1], books[:, 1] + books[:, 2]
    m = np.ones((len(books), N_ACTIONS), dtype=bool)
    for k, f in enumerate(TARGETS, start=1):
        m[:, k] = ~(np.abs(a - f * S) <= MASK_TOL * S)
    return m


def event_returns(e, m):
    """Public event code e = 2*[cushion=B] + [sign=+1]; magnitude m (public).
    Returns (core, A, B) simple returns."""
    s = 1 if (e & 1) else -1
    cushion_b = (e >> 1) & 1
    rc = m * s
    if cushion_b:
        return (rc, m * s, -m * s)
    return (rc, -m * s, m * s)


def event_returns_arr(events, m):
    events = np.asarray(events)
    s = np.where(events & 1, 1.0, -1.0)
    cb = (events >> 1) & 1
    rc = m * s
    ra = np.where(cb == 1, m * s, -m * s)
    rb = -ra
    return np.stack([rc, ra, rb], axis=-1)


def apply_returns(book, rets):
    return tuple(v * (1 + r) for v, r in zip(book, rets))


def apply_returns_batch(books, rets):
    return np.asarray(books) * (1.0 + np.asarray(rets))


def select(values, book, mask=None, tol=TIE_TOL):
    """Pick an action from values (len 6; masked entries ignored) with the frozen tie
    rule: within tol of the best -> HOLD, then lower turnover, then |f-1/2|, then smaller f."""
    if mask is None:
        mask = feasible_mask(book)
    vals = np.asarray(values, dtype=float)
    feas = [k for k in range(N_ACTIONS) if mask[k]]
    best = max(vals[k] for k in feas)
    cands = [k for k in feas if vals[k] >= best - tol]
    if HOLD in cands:
        return HOLD
    tos = {k: float(trade(tuple(float(x) for x in book), k)[1]) for k in cands}
    mt = min(tos.values())
    cands = [k for k in cands if tos[k] <= mt + TURNOVER_TOL]
    cands.sort(key=lambda k: (abs(TARGETS[k - 1] - 0.5), TARGETS[k - 1]))
    return cands[0]


def select_batch(values, books, masks=None, tol=TIE_TOL):
    books = np.asarray(books, dtype=float)
    if masks is None:
        masks = feasible_mask_batch(books)
    return np.array([select(values[i], books[i], masks[i], tol) for i in range(len(books))], dtype=np.int64)


def log_wealth(book):
    return math.log(sum(book))
