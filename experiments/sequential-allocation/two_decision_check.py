"""Two-decision hand check: enumerate all 27 non-anticipative policies exactly (stdlib Fractions only).

Written for the release to reproduce the reviewer's recorded two-decision illustration, whose original output was
recorded as JSON without a script. Invented arithmetic only: additive percentage points of a fixed notional, one
equity sleeve plus cash at zero interest, positions in {0, 1/2, 1}, start in cash, forced liquidation at t=2.

    t=0: in cash, observe s0=+1, choose w0.            Period-1 expected return: +1 in both regimes.
    t=1: observe s1, which reveals the hidden regime (Persistent w.p. q, else Fading); choose w1 for that regime.
         Period-2 expected return: +1 if Persistent, -1 if Fading.
    t=2: liquidate. Cost c per unit traded per side.

A non-anticipative policy is (w0, w1 | Persistent, w1 | Fading): 3 x 3 x 3 = 27 policies. A "precommitted schedule"
uses the same w1 in both regimes. The clairvoyant bound chooses w0 knowing the regime; it is infeasible and is
reported only as a bound, never as a comparator.

    python -I two_decision_check.py                 # the recorded cells: q = 1/2, c in {0.6, 0.8}
    python -I two_decision_check.py --q 0.3 --cost 0.5
"""
import argparse
import json
from fractions import Fraction as F
from itertools import product

POSITIONS = (F(0), F(1, 2), F(1))
RET1 = F(1)
RET2 = {"persistent": F(1), "fading": F(-1)}


def value(policy, q, c):
    """Exact expected net percentage points of fixed notional for (w0, w1_persistent, w1_fading)."""
    w0, wp, wf = policy
    first = -c * abs(w0) + w0 * RET1
    tail = {}
    for regime, w1 in (("persistent", wp), ("fading", wf)):
        tail[regime] = -c * abs(w1 - w0) + w1 * RET2[regime] - c * abs(w1)
    return first + q * tail["persistent"] + (1 - q) * tail["fading"]


def clairvoyant(q, c):
    """Best schedule chosen with knowledge of the regime at t=0 (infeasible bound)."""
    best = {}
    for regime in ("persistent", "fading"):
        best[regime] = max(-c * abs(w0) + w0 * RET1 - c * abs(w1 - w0) + w1 * RET2[regime] - c * abs(w1)
                           for w0, w1 in product(POSITIONS, repeat=2))
    return q * best["persistent"] + (1 - q) * best["fading"]


def check(q, c):
    q, c = F(q), F(c)
    policies = list(product(POSITIONS, repeat=3))
    vals = {p: value(p, q, c) for p in policies}
    best = max(vals.values())
    return {
        "fee_percentage_points_per_unit_per_side": float(c),
        "probability_persistent": float(q),
        "nonanticipative_policies_enumerated": len(policies),
        "best_precommitted_schedule": float(max(v for p, v in vals.items() if p[1] == p[2])),
        "best_feedback": float(best),
        "wait_initially_and_best_feedback": float(max(v for p, v in vals.items() if p[0] == 0)),
        "enter_fully_and_best_feedback": float(max(v for p, v in vals.items() if p[0] == 1)),
        "fixed_threshold_rule_enter_then_exit_if_fading": float(vals[(F(1), F(1), F(0))]),
        "clairvoyant_regime_at_entry_infeasible": float(clairvoyant(q, c)),
        "best_feasible_policies": [[float(w) for w in p] for p, v in vals.items() if v == best],
        "_exact": {"best_feedback": str(best), "clairvoyant": str(clairvoyant(q, c))},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=F, default=None)
    ap.add_argument("--cost", type=F, action="append")
    args = ap.parse_args(argv)
    q = args.q if args.q is not None else F(1, 2)
    costs = args.cost or [F(3, 5), F(4, 5)]
    out = {"scope": "invented two-decision arithmetic only; additive percentage points of fixed notional; positions "
                    "0/0.5/1, starting/ending in cash; law known, next regime not known at entry; not a market "
                    "backtest, fitted model, or Arena run",
           "cases": [check(q, c) for c in costs]}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
