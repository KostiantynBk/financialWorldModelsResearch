"""Gate 0 exact arithmetic for the fixed sequential-allocation toy (stdlib only, Fractions).

Fixture (fixed by the independent reviewer before calculation):
  intervals t=0..5; one equity, +/-40 bps per interval per unit of FIXED initial notional.
  P(+40 | sign +) = 0.65, P(+40 | sign -) = 0.35 (noise independent of type and sign transitions).
  s_0 = +/- with prob 1/2; hidden type persistent/fading with prob 1/2, independent of s_0, fixed per episode.
  P(sign unchanged | persistent) = 0.90, P(unchanged | fading) = 0.50.
  At t: observe signs s_0..s_t (and past outcomes, which carry no type information);
  choose target w in {0, 1/2, 1}; pay 10 bps * |w - w_prev|; earn w * r_t; then observe s_{t+1}.
  Start in cash (w_prev = 0), zero interest; terminal liquidation at t=6 costs 10 bps * |w_5|.
  Ties: smaller turnover, then lower position.
Arms: (a) Bayes belief-state DP, (b) pooled-law planner (retention 0.70 everywhere),
      (c) sign-following (1 on +, 0 on -), (d) cash. All scored by exact expectation under the true mixture.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

T = 6
WS = (F(0), F(1, 2), F(1))
COST = F(10)
MOVE = F(40)


def make(p_up_plus, ret_P, ret_F, prior_P=F(1, 2)):
    mu = {+1: MOVE * (2 * p_up_plus - 1), -1: MOVE * (2 * (1 - p_up_plus) - 1)}  # expected bps per unit w

    def choose(cands, w_prev):
        best = max(v for v, _ in cands)
        tied = sorted((w for v, w in cands if v == best), key=lambda w: (abs(w - w_prev), w))
        return best, tied[0]

    def type_weights(h):
        wP, wF = prior_P, 1 - prior_P
        for a, b in zip(h, h[1:]):
            wP *= ret_P if a == b else 1 - ret_P
            wF *= ret_F if a == b else 1 - ret_F
        return wP, wF

    def p_same_bayes(h):
        wP, wF = type_weights(h)
        return (wP * ret_P + wF * ret_F) / (wP + wF)

    def p_same_pooled(h):
        return F(7, 10)

    def planner(p_same):
        @lru_cache(maxsize=None)
        def V(h, w_prev):
            t = len(h) - 1
            s = h[-1]
            cands = []
            for w in WS:
                now = -COST * abs(w - w_prev) + mu[s] * w
                if t == T - 1:
                    cont = -COST * abs(w)  # terminal liquidation at t=6
                else:
                    q = p_same(h)
                    cont = q * V(h + (s,), w)[0] + (1 - q) * V(h + (-s,), w)[0]
                cands.append((now + cont, w))
            return choose(cands, w_prev)
        return (lambda h, w_prev: V(h, w_prev)[1]), V

    pol_a, Va = planner(p_same_bayes)
    pol_b, Vb = planner(p_same_pooled)
    pol_c = lambda h, w_prev: F(1) if h[-1] == 1 else F(0)
    pol_d = lambda h, w_prev: F(0)

    def evaluate(pol):
        """Exact expected net bps under the true two-type mixture (all 2^6 sign paths)."""
        total = F(0)

        def rec(h, w_prev, wP, wF, acc):
            nonlocal total
            t = len(h) - 1
            s = h[-1]
            w = pol(h, w_prev)
            acc2 = acc - COST * abs(w - w_prev) + mu[s] * w
            if t == T - 1:
                total += (wP + wF) * (acc2 - COST * abs(w))
                return
            for s2 in (s, -s):
                same = s2 == s
                rec(h + (s2,), w, wP * (ret_P if same else 1 - ret_P),
                    wF * (ret_F if same else 1 - ret_F), acc2)

        for s0 in (1, -1):
            rec((s0,), F(0), F(1, 2) * prior_P, F(1, 2) * (1 - prior_P), F(0))
        return total

    return dict(a=pol_a, b=pol_b, c=pol_c, d=pol_d, evaluate=evaluate, Va=Va, Vb=Vb,
                type_weights=type_weights)


def own_path_actions(m, k, h):
    w = F(0)
    acts = []
    for i in range(1, len(h) + 1):
        w = m[k](h[:i], w)
        acts.append(w)
    return acts


def first_difference(m, other):
    for L in range(1, T + 1):
        for h in product((1, -1), repeat=L):
            aa, ao = own_path_actions(m, 'a', h), own_path_actions(m, other, h)
            if aa[-1] != ao[-1]:
                return h, aa, ao
    return None


def sgn(h):
    return ''.join('+' if s > 0 else '-' for s in h)


def fmt(x):
    return f"{x} = {float(x):.6f}"


def main():
    out = []
    m = make(F(65, 100), F(9, 10), F(1, 2))
    vals = {k: m['evaluate'](m[k]) for k in 'abcd'}
    dp = F(1, 2) * m['Va']((1,), F(0))[0] + F(1, 2) * m['Va']((-1,), F(0))[0]
    out.append("PRIMARY CELL (expected net bps per six-interval episode, true mixture)")
    for k, name in zip('abcd', ['(a) Bayes belief-state DP', '(b) pooled-law planner r=0.70',
                                '(c) sign-following 1/0', '(d) cash']):
        out.append(f"  {name}: {fmt(vals[k])}")
    out.append(f"  check: Bayes DP root value {fmt(dp)}; equals exact evaluation: {dp == vals['a']}")
    best_k = max('bcd', key=lambda k: vals[k])
    adv = vals['a'] - vals[best_k]
    out.append(f"  best of (b,c,d): ({best_k}); Bayes advantage {fmt(adv)} bps")
    out.append(f"  GATE (advantage strictly > 1 bp): {'PASS' if adv > 1 else 'FAIL'}")
    for k in 'bc':
        d = first_difference(m, k)
        if d:
            h, aa, ao = d
            wP, wF = m['type_weights'](h)
            out.append(f"  first differing history vs ({k}): signs {sgn(h)} (decision t={len(h)-1}, "
                       f"P(persistent|h)={wP/(wP+wF)}): Bayes targets {[str(x) for x in aa]}; "
                       f"({k}) targets {[str(x) for x in ao]}")
        else:
            out.append(f"  no observable history where Bayes and ({k}) act differently")
    # full policy table for the auditor: all 64 histories' own-path target sequences for a and b
    out.append("  Policy table (signs s0..s5 -> Bayes targets | pooled targets), only rows that differ:")
    ndiff = 0
    for h in product((1, -1), repeat=T):
        aa, ab = own_path_actions(m, 'a', h), own_path_actions(m, 'b', h)
        if aa != ab:
            ndiff += 1
            out.append(f"    {sgn(h)}: {' '.join(str(x) for x in aa)} | {' '.join(str(x) for x in ab)}")
    out.append(f"  sign paths with any Bayes/pooled difference: {ndiff}/64")

    m1 = make(F(65, 100), F(7, 10), F(7, 10))
    a1, b1 = m1['evaluate'](m1['a']), m1['evaluate'](m1['b'])
    out.append("CONTROL 1 (both types retention 0.70)")
    out.append(f"  Bayes {fmt(a1)}; pooled {fmt(b1)}; equal: {a1 == b1}; "
               f"any policy difference: {first_difference(m1, 'b') is not None}")
    m2 = make(F(1, 2), F(9, 10), F(1, 2))
    vals2 = {k: m2['evaluate'](m2[k]) for k in 'abcd'}
    out.append("CONTROL 2 (alpha=0: P(+40)=0.5 for both signs)")
    out.append("  " + "; ".join(f"({k}) {fmt(v)}" for k, v in vals2.items()))
    out.append(f"  Bayes == 0 == cash: {vals2['a'] == 0 == vals2['d']}")
    print("\n".join(out))


if __name__ == '__main__':
    main()
