"""Complete greedy decision tables from a frozen chooser (no law access).

Index convention: w = warm-up index sum_k e_k * 4**(3-k) over periods 1..4;
o5, o6 = event codes of periods 5, 6. d1[w], d2[w,o5], d3[w,o5,o6].
books2/books3 = own book at decisions 2/3 (audit only; evaluators recompute)."""
import numpy as np

from .common import N_PERIODS, warmup_events
from .ledger import START_BOOK, trade_batch, apply_returns_batch, event_returns_arr


def build_table(chooser, m):
    """chooser(prefix (n,7), books (n,3), d) -> actions (n,)."""
    W = np.arange(256)
    p1 = np.full((256, N_PERIODS), -1, dtype=np.int64)
    p1[:, :4] = np.stack(warmup_events(W), axis=1)
    b1 = np.tile(np.array(START_BOOK, dtype=float), (256, 1))
    a1 = np.asarray(chooser(p1, b1, 1), dtype=np.int64)
    t1, _ = trade_batch(b1, a1)

    p2 = np.repeat(p1, 4, axis=0)
    o5 = np.tile(np.arange(4), 256)
    p2[:, 4] = o5
    b2 = apply_returns_batch(np.repeat(t1, 4, axis=0), event_returns_arr(o5, m))
    a2 = np.asarray(chooser(p2, b2, 2), dtype=np.int64)
    t2, _ = trade_batch(b2, a2)

    p3 = np.repeat(p2, 4, axis=0)
    o6 = np.tile(np.arange(4), 1024)
    p3[:, 5] = o6
    b3 = apply_returns_batch(np.repeat(t2, 4, axis=0), event_returns_arr(o6, m))
    a3 = np.asarray(chooser(p3, b3, 3), dtype=np.int64)
    return dict(d1=a1.astype(np.int8), d2=a2.reshape(256, 4).astype(np.int8),
                d3=a3.reshape(256, 4, 4).astype(np.int8), books2=b2.reshape(256, 4, 3),
                books3=b3.reshape(256, 4, 4, 3), magnitude=np.array(float(m)))


def terminal_wealth(table, m):
    """Recompute books from actions only; returns W_T (256,4,4,4) indexed [w,o5,o6,o7]
    and the recomputed books2/books3 for cross-checking the stored ones."""
    b1 = np.tile(np.array(START_BOOK, dtype=float), (256, 1))
    t1, _ = trade_batch(b1, table["d1"].astype(np.int64))
    o = np.arange(4)
    b2 = apply_returns_batch(np.repeat(t1, 4, axis=0), event_returns_arr(np.tile(o, 256), m))
    t2, _ = trade_batch(b2, table["d2"].reshape(-1).astype(np.int64))
    b3 = apply_returns_batch(np.repeat(t2, 4, axis=0), event_returns_arr(np.tile(o, 1024), m))
    t3, _ = trade_batch(b3, table["d3"].reshape(-1).astype(np.int64))
    bT = apply_returns_batch(np.repeat(t3, 4, axis=0), event_returns_arr(np.tile(o, 4096), m))
    return bT.sum(1).reshape(256, 4, 4, 4), b2.reshape(256, 4, 3), b3.reshape(256, 4, 4, 3)
