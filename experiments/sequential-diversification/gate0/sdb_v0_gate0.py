"""sdb-v0-gate0: exact enumeration for the invented Sequential Diversification Benchmark v0.

Governing spec (both frozen before results): the SDB gate-0 clarification plan, SHA-256
67c981ce023c02bc88d12167dfef7c44f10f360b477bed32c0e288ee66423fec, and the proposed SDB v0 law, SHA-256
e749172eccc366ef61dcaa52163d3c8f7dd93adf23ff9d7f67f7ee37eec0816b.
Standard library only. No sampling, no training, no data, no network. Run: python -I sdb_v0_gate0.py

Law: hidden identity J (A/B), equiprobable at warm-up period 1, switches w.p. 1/10 between consecutive
periods. Each period: fair core sign h; the cushion (basket moving opposite the core) equals J w.p. 4/5.
Gross factors: C = 1+h/10, cushion = 1-h/10, other basket = 1+h/10. Fee 1/1000 of each leg's own notional.
4 public warm-up periods (no positions), then decisions at the start of periods 5, 6, 7; fill at the boundary
price before that period's draws. Endowment at decision 1: core 1, A 1/2, B 1/2. Mark after period 7.
Warm-up core signs are irrelevant to positions and are marginalised: 4^7 paths -> 2^4 warm-up cushion
sequences x 4^3 decision-period outcomes. State = (completed public cushion history, own book (c,a,b), t);
the book carries the core/satellite ratio as well as the satellite split.
"""
from fractions import Fraction as Fr
from decimal import Decimal, getcontext
from itertools import product

getcontext().prec = 60
U = Fr(1, 10)
EPS = Fr(1, 5)          # P(cushion != J)
LAM = Fr(1, 10)         # switch probability between consecutive periods
K = Fr(1, 1000)         # fee per leg, fraction of that leg's own notional
W_UP = 4
T = 3
TARGETS = (Fr(0), Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1))
TIE = Decimal("1e-14")
HOLD = "HOLD"
START = (Fr(1), Fr(1, 2), Fr(1, 2))


def D(fr):
    return Decimal(fr.numerator) / Decimal(fr.denominator)


# ---------------------------------------------------------------- law: exact forward filter
def predictive_A(hist):
    """P(next cushion = A | completed cushion history), exact. Prior P(J=A) = 1/2 at period 1."""
    b = Fr(1, 2)
    for o in hist:
        la = (1 - EPS) if o == "A" else EPS
        lb = EPS if o == "A" else (1 - EPS)
        post = b * la / (b * la + (1 - b) * lb)
        b = post * (1 - LAM) + (1 - post) * LAM
    return b * (1 - EPS) + (1 - b) * EPS


def seq_prob(hist):
    p = Fr(1)
    for i, o in enumerate(hist):
        pa = predictive_A(hist[:i])
        p *= pa if o == "A" else 1 - pa
    return p


def outcomes(hist):
    pa = predictive_A(hist)
    for h in (1, -1):
        yield h, "A", Fr(1, 2) * pa
        yield h, "B", Fr(1, 2) * (1 - pa)


# ---------------------------------------------------------------- ledger
def trade(book, act):
    """(new_book, fee, turnover). Exact self-financing satellite rotation, no residual cash, core untouched."""
    c, a, b = book
    if act == HOLD:
        return book, Fr(0), Fr(0)
    x = act
    S = a + b
    y = a / S
    if x == y:
        return book, Fr(0), Fr(0)
    if x < y:   # sell A, buy B
        s = S * (y - x) * (1 + K) / (1 + K * (1 - 2 * x))
        buy = s * (1 - K) / (1 + K)
        a2, b2 = a - s, b + buy
    else:       # sell B, buy A
        s = S * (x - y) * (1 + K) / (1 + K * (2 * x - 1))
        buy = s * (1 - K) / (1 + K)
        a2, b2 = a + buy, b - s
    fee = K * (s + buy)
    assert a2 >= 0 and b2 >= 0
    assert a2 / (a2 + b2) == x, "target fraction after fees"
    assert S - (a2 + b2) == fee, "fee identity"
    assert s * (1 - K) == buy * (1 + K), "self-financing"
    return (c, a2, b2), fee, s + buy


def grow(book, h, cush):
    c, a, b = book
    up, dn = 1 + h * U, 1 - h * U
    return (c * up, a * (dn if cush == "A" else up), b * (dn if cush == "B" else up))


_ln = {}
def ln(fr):
    v = _ln.get(fr)
    if v is None:
        v = D(fr).ln()
        _ln[fr] = v
    return v


def actions(book):
    c, a, b = book
    y = a / (a + b)
    return [HOLD] + [x for x in TARGETS if x != y]   # dedupe target == current fraction


def pick(cands):
    """(value, act, turnover) list -> (act, best). Ties within 1e-14 nats: HOLD, less turnover, nearest 1/2, smaller."""
    best = max(v for v, _, _ in cands)
    tied = [it for it in cands if best - it[0] <= TIE]
    tied.sort(key=lambda it: (0, 0, 0, 0) if it[1] == HOLD else (1, it[2], abs(it[1] - Fr(1, 2)), it[1]))
    return tied[0][1], best


# ---------------------------------------------------------------- one-step net log optimiser (C1, M)
def one_step_value(book, act, pA):
    nb, _, _ = trade(book, act)
    W = sum(book)
    v = Decimal(0)
    for h in (1, -1):
        for cush, pc in (("A", pA), ("B", 1 - pA)):
            pr = Fr(1, 2) * pc
            if pr:
                v += D(pr) * (ln(sum(grow(nb, h, cush))) - ln(W))
    return v


def one_step(book, pA):
    return pick([(one_step_value(book, act, pA), act, trade(book, act)[2]) for act in actions(book)])


# ---------------------------------------------------------------- policies: (completed hist, own book, t) -> action
def pol_H(hist, book, t):
    return HOLD


def pol_F(hist, book, t):
    return Fr(1, 2)


def pol_C1(hist, book, t):
    pA = Fr(1 + sum(1 for o in hist[-4:] if o == "A"), 6)
    return one_step(book, pA)[0]


def pol_M(hist, book, t):
    return one_step(book, predictive_A(hist))[0]


_V = {}
def V(hist, book, t):
    """Optimal expected terminal log wealth from decision t given public history and own book (causal DP)."""
    key = (hist, book, t)
    if key not in _V:
        if t == T:
            _V[key] = (ln(sum(book)), None)
        else:
            cands = []
            for act in actions(book):
                nb, _, to = trade(book, act)
                v = sum((D(pr) * V(hist + (cush,), grow(nb, h, cush), t + 1)[0]
                         for h, cush, pr in outcomes(hist)), Decimal(0))   # average, then maximise
                cands.append((v, act, to))
            act, best = pick(cands)
            _V[key] = (best, act)
    return _V[key]


def pol_K(hist, book, t):
    return V(hist, book, t)[1]


# ---------------------------------------------------------------- independent causal evaluator
def evaluate(policy, record=None):
    """Exact expectation under the true law; the policy is queried only with completed history and own book."""
    acc = dict(p=Fr(0), elog=Decimal(0), efee=Fr(0), eW=Fr(0), trades=Fr(0))
    for wu in product("AB", repeat=W_UP):
        stack = [(wu, START, 0, seq_prob(wu), Fr(0), 0)]
        while stack:
            hist, book, t, p, fees, ntr = stack.pop()
            if t == T:
                acc["p"] += p
                acc["elog"] += D(p) * (ln(sum(book)) - ln(Fr(2)))
                acc["efee"] += p * fees
                acc["eW"] += p * sum(book)
                acc["trades"] += p * ntr
                continue
            act = policy(hist, book, t)
            if record is not None:
                record.setdefault((hist, book, t), set()).add(act)
            nb, fee, to = trade(book, act)
            for h, cush, pr in outcomes(hist):
                stack.append((hist + (cush,), grow(nb, h, cush), t + 1, p * pr, fees + fee, ntr + (1 if to else 0)))
    return acc


def swapped(policy):
    sw = {"A": "B", "B": "A"}
    def pol(hist, book, t):
        c, a, b = book
        act = policy(tuple(sw[o] for o in hist), (c, b, a), t)
        return act if act == HOLD else 1 - act
    return pol


def main():
    out = []
    P = out.append
    pols = {"H": pol_H, "F": pol_F, "C1": pol_C1, "M": pol_M, "K": pol_K}
    recK = {}
    res = {n: evaluate(p, recK if n == "K" else None) for n, p in pols.items()}
    bp = lambda d: d * 10000

    P("sdb-v0-gate0 exact enumeration (u=1/10, eps=1/5, lam=1/10, k=1/1000 per leg, W=4, T=3)")
    P("metric: 10000*E[log(W_T/2)] = net log bp per three-decision episode")
    for n in pols:
        r = res[n]
        P(f"  {n:2s}: {bp(r['elog']):+.10f} bp | E fees ${float(r['efee']):.10f} | E W_T {float(r['eW']):.12f}"
          f" | E #trading boundaries {float(r['trades']):.6f}")
    best = max(("H", "F", "C1"), key=lambda n: res[n]["elog"])
    gA = bp(res["K"]["elog"] - res[best]["elog"])
    gM = bp(res["K"]["elog"] - res["M"]["elog"])
    gH = bp(res["K"]["elog"] - res["H"]["elog"])
    P(f"gaps: K - best(H,F,C1) [best={best}] = {gA:+.10f} bp ; K - M = {gM:+.10f} bp ; K - H = {gH:+.10f} bp")
    P(f"also: C1 - H = {bp(res['C1']['elog'] - res['H']['elog']):+.10f} bp ; M - H = "
      f"{bp(res['M']['elog'] - res['H']['elog']):+.10f} bp ; F - H = {bp(res['F']['elog'] - res['H']['elog']):+.10f} bp")
    P(f"GATE A (economic room: K - max(H,F,C1) > 1 bp): {'PASS (opportunity only)' if gA > 1 else 'FAIL'}")
    P(f"GATE B (learning room: K - H >= 1 bp): {'PASS' if gH >= 1 else 'FAIL'}")

    P("CONTROLS")
    ok = True
    for n in pols:
        r = res[n]
        c = r["p"] == 1 and r["eW"] == 2 - r["efee"]
        ok &= c
        P(f"  {n}: probabilities sum to 1 and E W_T == 2 - E fees exactly: {c}")
    root = sum((D(seq_prob(wu)) * V(wu, START, 0)[0] for wu in product("AB", repeat=W_UP)), Decimal(0)) - ln(Fr(2))
    d = abs(root - res["K"]["elog"])
    c = d < Decimal("1e-40"); ok &= c
    P(f"  K DP root == independent evaluator: {c} (|diff| {d:.1E})")
    c = all(res["K"]["elog"] >= res[n]["elog"] for n in pols); ok &= c
    P(f"  K >= every comparator: {c}")
    c = all(len(v) == 1 for v in recK.values()); ok &= c
    P(f"  K action determined by (completed history, own book, t) at all {len(recK)} visited nodes: {c}")
    for n, pol in pols.items():
        rs = evaluate(swapped(pol))
        d = abs(rs["elog"] - res[n]["elog"])
        c = d < Decimal("1e-40") and rs["efee"] == res[n]["efee"]; ok &= c
        P(f"  label swap preserves value and fees for {n}: {c} (|diff| {d:.1E})")
    for core in (Fr(1), Fr(2), Fr(1, 2)):
        act, _ = one_step((core, Fr(1, 2), Fr(1, 2)), Fr(1, 2))
        c = act == HOLD; ok &= c
        P(f"  symmetric one-step (P(cushion A)=1/2, satellite 50/50, core {core}): {act}: {c}")
    q = 1 / (1 + K)
    nb, _, _ = trade(START, Fr(0))
    c = sum(grow(nb, 1, "B")) * sum(grow(nb, -1, "B")) == (1 - U**2) * (1 + q**2) + 2 * q * (1 + U**2); ok &= c
    P(f"  positive control: full switch W_up*W_down ledger == (1-u^2)(1+q^2)+2q(1+u^2): {c}")
    c = K < U**2 / 2 and one_step_value(START, Fr(0), Fr(0)) > one_step_value(START, HOLD, Fr(0)); ok &= c
    P(f"  positive control: k<u^2/2 and full switch to B beats HOLD when cushion surely B: {c}")
    P(f"  positive control: one-step choice when cushion surely B: {one_step(START, Fr(0))[0]}")
    P(f"ALL CONTROLS PASS: {ok}")

    P("first decision by warm-up cushion sequence: prob | P(next cushion A) | K | M | C1")
    for wu in product("AB", repeat=W_UP):
        P(f"  {''.join(wu)} | {float(seq_prob(wu)):.6f} | {float(predictive_A(wu)):.6f} | "
          f"{pol_K(wu, START, 0)} | {pol_M(wu, START, 0)} | {pol_C1(wu, START, 0)}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
