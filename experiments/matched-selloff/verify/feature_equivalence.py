"""Train/deploy feature equivalence audit (features only; no fit, no weights, no evaluation data).

Compares the learner's TRAINING-side feature path (price_shocks on full episode arrays +
decision_states + lag slices) with its DEPLOYMENT path (window_inputs) fed with exactly the
observation windows the frozen scorer builds (scorer.make_obs, window=12), for every episode and
decision k=12..71. The learner module is loaded read-only by path. aux values are invented
(equivalence must hold for any aux).

Release change: originally pointed at the study's recorded training library; it now takes any
price tape (`.npz` with `open`, `close` float64 [E,72,5]) and is exercised by the tests on a
fabricated tape. Usage:
    python -I -B verify/feature_equivalence.py <market/src> <learner/src/adapt_policy_np.py> <tape.npz>
"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

AUX = {"mu0": 3e-4, "var0": 2.1e-5, "mm0": 2.0e-5, "s20": 5.5e-5}   # invented


def load_modules(market_src, learner_py):
    if market_src not in sys.path:
        sys.path.insert(0, market_src)
    from adaptmkt import scorer  # frozen evaluator observation builder
    spec = importlib.util.spec_from_file_location("learner_dep", learner_py)
    dep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dep)
    return scorer, dep


def audit(opn, close, scorer, dep, aux=AUX) -> dict:
    E = opn.shape[0]
    X = dep.price_shocks(opn, close)
    SD = dep.decision_states(X, aux)
    st_mismatch = lag_mismatch = feat_mismatch = 0
    max_abs = 0.0
    for k in range(12, 72):
        obs = scorer.make_obs(opn, close, k, np.zeros((E, 5)), np.full(E, 1e4), 12)
        lag_d, S_d = dep.window_inputs(obs["open_win"], obs["close_win"], aux)
        S_t = SD[:, k]
        lag_t = X[:, k - dep.LOOKBACK:k]
        st_mismatch += int(S_d.tobytes() != S_t.tobytes())
        lag_mismatch += int(lag_d.tobytes() != lag_t.tobytes())
        Fd, Ft = dep.state_features(S_d, aux), dep.state_features(S_t, aux)
        feat_mismatch += int(Fd.tobytes() != Ft.tobytes())
        max_abs = max(max_abs, float(np.abs(S_d - S_t).max()), float(np.abs(lag_d - lag_t).max()))
    return {"episodes": E, "decisions": 60, "state_byte_mismatch_decisions": st_mismatch,
            "lag_byte_mismatch_decisions": lag_mismatch, "common_feature_byte_mismatch_decisions": feat_mismatch,
            "max_abs_diff": max_abs,
            "note": "state is re-initialised at fit constants at the start of each 12-session window in BOTH paths"}


def main(argv):
    market_src, learner_py, tape = (os.path.abspath(a) for a in argv[:3])
    scorer, dep = load_modules(market_src, learner_py)
    with np.load(tape, allow_pickle=False) as z:
        opn, close = z["open"], z["close"]
    res = audit(opn, close, scorer, dep)
    res["learner_module_sha256"] = hashlib.sha256(open(learner_py, "rb").read()).hexdigest()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
