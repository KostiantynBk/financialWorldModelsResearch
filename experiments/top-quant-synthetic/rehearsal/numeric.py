"""Small stdlib numerics: summary statistics, ridge regression, digests."""
from __future__ import annotations

import hashlib
import json
import math
import statistics


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def stdev(xs):
    xs = list(xs)
    return statistics.stdev(xs) if len(xs) > 1 else float("nan")


def median(xs, default=float("nan")):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return statistics.median(xs) if xs else default


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def solve(a, b):
    """Gaussian elimination with partial pivoting for a small dense system a x = b."""
    n = len(a)
    m = [list(map(float, row)) + [float(v)] for row, v in zip(a, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-14:
            raise ValueError("singular system")
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                if f:
                    m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def ridge(x_rows, y, lam):
    """Ridge with an unpenalized intercept on already-standardized features. Returns [b0, b1..bp]."""
    p = len(x_rows[0])
    xs = [[1.0] + list(r) for r in x_rows]
    a = [[sum(r[i] * r[j] for r in xs) for j in range(p + 1)] for i in range(p + 1)]
    for i in range(1, p + 1):
        a[i][i] += lam
    b = [sum(r[i] * v for r, v in zip(xs, y)) for i in range(p + 1)]
    return solve(a, b)


def digest(obj) -> str:
    """SHA-256 of a canonical JSON rendering (floats via repr). Verifies local replay; not a timestamp authority."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=repr).encode()).hexdigest()


def seed_for(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)
