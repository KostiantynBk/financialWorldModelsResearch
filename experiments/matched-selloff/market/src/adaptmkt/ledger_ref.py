"""Independent scalar Decimal (50 digits) reference ledger; different root finder (bisection
on exact piecewise-linear f, then exact segment solve). Used to replay recorded actions and
cross-check every mark of the vectorized ledger."""

from __future__ import annotations

from decimal import Decimal, localcontext

PREC = 50
FEE = Decimal("0.001")


def D(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(float(x))   # exact binary value of the float


def _root(H, C, keep, w, c):
    rest = Decimal(1) - keep
    P = rest * (sum(H) + C)
    if P == 0:
        return Decimal(0)
    R = [rest * h for h in H]

    def f(y):
        return y + c * sum(abs(wi * y - ri) for wi, ri in zip(w, R)) - P

    lo, hi = Decimal(0), P            # f(0) <= 0 <= f(P)
    bps = sorted({ri / wi for wi, ri in zip(w, R) if wi > 0 and 0 < ri / wi < P})
    # bisection over breakpoint list to find the linear segment, then exact segment solve
    pts = [lo] + bps + [hi]
    a, b = 0, len(pts) - 1
    while b - a > 1:
        m = (a + b) // 2
        if f(pts[m]) < 0:
            a = m
        else:
            b = m
    x0, x1 = pts[a], pts[b]
    f0, f1 = f(x0), f(x1)
    if f0 >= 0:
        return x0
    return x0 - f0 * (x1 - x0) / (f1 - f0)


def replay_account(opens, closes, actions, k0, cash0=10000.0, c=FEE):
    """opens/closes: [T][N] floats; actions: list of (keep, w_cash, w[N]) for k=k0..k0+len-1.
    Returns list of (nav_open_pre, nav_open_post, nav_close, fee) as Decimals."""
    out = []
    with localcontext() as ctx:
        ctx.prec = PREC
        sh = [Decimal(0)] * len(opens[0])
        cash = D(cash0)
        for j, (keep, w_cash, w) in enumerate(actions):
            k = k0 + j
            o = [D(x) for x in opens[k]]
            keep_d, w_d = D(keep), [D(x) for x in w]
            H = [s * p for s, p in zip(sh, o)]
            V = sum(H) + cash
            if keep_d == 1:
                new_sh, fee = list(sh), Decimal(0)
            else:
                Y = _root(H, cash, keep_d, w_d, c)
                new_sh = [keep_d * s + wi * Y / p for s, wi, p in zip(sh, w_d, o)]
                fee = c * sum(abs(a - b) * p for a, b, p in zip(new_sh, sh, o))
            cash = cash - sum((a - b) * p for a, b, p in zip(new_sh, sh, o)) - fee
            sh = new_sh
            Vp = sum(s * p for s, p in zip(sh, o)) + cash
            Vc = sum(s * D(p) for s, p in zip(sh, closes[k])) + cash
            out.append((V, Vp, Vc, fee))
    return out
