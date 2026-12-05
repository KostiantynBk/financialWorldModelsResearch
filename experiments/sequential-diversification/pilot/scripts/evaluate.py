"""Exact evaluator (PROTOCOL §8). Second and last program that reads law/law.json.
main() refuses to run unless MANIFEST.json exists, current capsule/table hashes match it,
and --authorized is passed. Pure functions take the law as an argument (tests use fabricated laws)."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import warmup_events  # noqa: E402
from src.ledger import FEE, START_BOOK, trade_batch  # noqa: E402
from src.models import HMMBelief, plan_choose, wm_probs  # noqa: E402
from src.tables import build_table, terminal_wealth  # noqa: E402
from src.policies import sha256_file, load_wm, _load_arrays  # noqa: E402

LAW = ROOT / "law" / "law.json"


def law_model(law):
    if law["p_initial_A"] != 0.5:
        raise ValueError("planner assumes P(h_1=A)=1/2")
    return HMMBelief(law["p_switch"], 1 - law["p_cushion_equals_identity"], law["p_core_plus"])


def path_probs(model):
    """P[w,o5,o6,o7] for all 4^7 public paths (hidden identity marginalised)."""
    P = np.zeros((256, 4, 4, 4))
    for w in range(256):
        p, b = 1.0, None
        for i, e in enumerate(warmup_events(w)):
            pr = model.prior_next(b, i)
            p *= model.event_probs(pr)[e]
            b = model.posterior(pr, e)
        pr5 = model.prior_next(b, 4)
        for o5 in range(4):
            p5, b5 = p * model.event_probs(pr5)[o5], model.posterior(pr5, o5)
            pr6 = model.prior_next(b5, 5)
            for o6 in range(4):
                p6, b6 = p5 * model.event_probs(pr6)[o6], model.posterior(pr6, o6)
                P[w, o5, o6] = p6 * model.event_probs(model.prior_next(b6, 6))
    return P


def score(table, P, m):
    WT, b2, b3 = terminal_wealth(table, m)
    if not (np.array_equal(b2, table["books2"]) and np.array_equal(b3, table["books3"])):
        raise ValueError("table books disagree with ledger recomputation")
    v = 10000.0 * np.log(WT / 2.0)
    contrib = P * v
    b1 = np.tile(np.array(START_BOOK), (256, 1))
    _, to1 = trade_batch(b1, table["d1"].astype(np.int64))
    _, to2 = trade_batch(b2.reshape(-1, 3), table["d2"].reshape(-1).astype(np.int64))
    _, to3 = trade_batch(b3.reshape(-1, 3), table["d3"].reshape(-1).astype(np.int64))
    fees = FEE * (to1[:, None, None, None] + to2.reshape(256, 4, 1, 1) + to3.reshape(256, 4, 4, 1))
    pw = P.sum((1, 2, 3))
    cush_pat = np.array([sum(((e >> 1) & 1) << (3 - i) for i, e in enumerate(warmup_events(w))) for w in range(256)])
    by_pat = {}
    for c in range(16):
        sel = cush_pat == c
        mass = float(pw[sel].sum())
        by_pat["".join("AB"[(c >> (3 - i)) & 1] for i in range(4))] = dict(
            prob=mass, contribution_bps=float(contrib[sel].sum()),
            conditional_bps=float(contrib[sel].sum() / mass) if mass > 0 else None)
    acts = {}
    P2, P3 = P.sum((2, 3)), P.sum(3)
    for k, wts in (("d1", pw), ("d2", P2), ("d3", P3)):
        a = table[k].astype(int)
        acts[k] = [float(wts[a == j].sum()) for j in range(6)]
    return dict(score_bps=float(contrib.sum()), prob_total=float(P.sum()),
                expected_fees_bps_of_initial=float((P * fees).sum() / 2.0 * 10000.0),
                prob_weighted_action_freq=acts, by_warmup_cushion_pattern=by_pat,
                by_warmup_index_bps=contrib.sum((1, 2, 3)).tolist())


def reference_table(model, m, myopic=False):
    def chooser(prefix, books, d):
        return [plan_choose(model, [int(x) for x in p[:3 + d]], b, d, m, myopic) for p, b in zip(prefix, books)]
    return build_table(chooser, m)


def kl_report(model, predict):
    """E_true[KL(true || predicted)] of the next event, per period t=1..7, weighted by true prefix prob."""
    out = {}
    for t in range(1, 8):
        prefixes = list(itertools.product(range(4), repeat=t - 1))
        arr = np.full((len(prefixes), 7), -1, dtype=np.int64)
        for i, pf in enumerate(prefixes):
            arr[i, :t - 1] = pf
        Q = predict(arr, t)
        kl = 0.0
        for i, pf in enumerate(prefixes):
            p, b = 1.0, None
            for j, e in enumerate(pf):
                pr = model.prior_next(b, j)
                p *= model.event_probs(pr)[e]
                b = model.posterior(pr, e)
            tp = model.event_probs(model.prior_next(b, t - 1))
            nz = tp > 0
            kl += p * float((tp[nz] * np.log(tp[nz] / Q[i][nz])).sum())
        out[t] = kl
    out["traded_mean_5_7"] = float(np.mean([out[5], out[6], out[7]]))
    return out


FIXED = ("C2", "H", "C1", "F")


def paired(scores):
    res = {}
    pairs = [("I", "R"), ("I", "N"), ("I", "X"), ("R", "X"), ("I", "D"), ("I", "C2"), ("R", "D"),
             ("X", "D")] + [(a, c) for a in ("R", "I", "N", "X", "D") for c in ("H", "C1", "F")]
    for a, b in pairs:
        per = []
        for s in (0, 1):
            ka = a if a in FIXED else f"{a}_s{s}"
            kb = b if b in FIXED else f"{b}_s{s}"
            if ka in scores and kb in scores:
                per.append(scores[ka] - scores[kb])
        if len(per) == 2:
            res[f"{a}-{b}"] = dict(s0=per[0], s1=per[1], mean=float(np.mean(per)))
    return res, screen(scores)


def screen(scores, min_bp=0.5, min_regret_frac=0.25):
    """PRE_FIT_ADDENDUM §4 (navigator screen). For arm in (I, N) and BOTH seeds s: beat R_s and
    X_s by >= min_bp AND by >= min_regret_frac * (K - comparator). Signal = I passes and N does not."""
    def passes(arm):
        detail, ok = {}, True
        for s in (0, 1):
            for comp in ("R", "X"):
                gain = scores[f"{arm}_s{s}"] - scores[f"{comp}_s{s}"]
                regret = scores["K"] - scores[f"{comp}_s{s}"]
                good = gain >= min_bp and gain >= min_regret_frac * regret
                detail[f"s{s}_vs_{comp}"] = dict(gain_bps=gain, comparator_regret_bps=regret, passes=good)
                ok = ok and good
        return ok, detail
    i_ok, i_det = passes("I")
    n_ok, n_det = passes("N")
    return dict(I_passes=i_ok, N_passes=n_ok, promising_signal=bool(i_ok and not n_ok),
                I_detail=i_det, N_detail=n_det, rule="both seeds; vs R and X; >=0.5 bp and >=25% of regret; N must not pass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--authorized", action="store_true")
    args = ap.parse_args()
    if not args.authorized:
        sys.exit("Evaluation requires explicit authorization (--authorized).")
    man_p = ROOT / "MANIFEST.json"
    if not man_p.exists():
        sys.exit("Not frozen: MANIFEST.json missing.")
    man = json.loads(man_p.read_text())
    for rel, h in man["files"].items():
        if rel.split("/")[0] in ("capsules", "tables", "src", "tapes") and sha256_file(ROOT / rel) != h:
            sys.exit(f"post-freeze change detected: {rel}")
    out_p = ROOT / "eval" / "results.json"
    if out_p.exists():
        sys.exit("eval/results.json exists: single evaluation only.")
    law = json.loads(LAW.read_text())
    model, m = law_model(law), law["magnitude"]
    P = path_probs(model)
    scores, details = {}, {}
    for f in sorted((ROOT / "tables").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            tab = {k: z[k] for k in z.files}
        if float(tab["magnitude"]) != m:
            sys.exit("table magnitude differs from law")
        details[f.stem] = score(tab, P, m)
        scores[f.stem] = details[f.stem]["score_bps"]
    for name, my in (("K", False), ("M", True)):
        details[name] = score(reference_table(model, m, my), P, m)
        scores[name] = details[name]["score_bps"]
    diffs, signal = paired(scores)
    KH = scores["K"] - scores["H"]
    frac = {k: (v - scores["H"]) / KH for k, v in scores.items()} if KH != 0 else None
    kl = {}
    for s in (0, 1):
        wm, _ = load_wm(ROOT / "capsules" / f"WM_s{s}")
        kl[f"WM_s{s}"] = kl_report(model, lambda arr, t, wm=wm: wm_probs(wm, arr, t))
    bp = _load_arrays(ROOT / "capsules" / "BLIND", json.loads((ROOT / "capsules/BLIND/config.json").read_text()))["p"]
    kl["BLIND"] = kl_report(model, lambda arr, t: np.tile(bp, (len(arr), 1)))
    c2 = json.loads((ROOT / "capsules/C2/config.json").read_text())
    hm = HMMBelief(c2["q"], c2["eps"], c2["p_plus"])
    kl["C2_HMM"] = kl_report(model, lambda arr, t: np.array([hm.next_event_probs([int(x) for x in r[:t - 1]]) for r in arr]))
    res = dict(units="10000*E log(W_T/2), net log bps per three-decision episode",
               manifest_combined_sha256=man["combined_sha256"], scores_bps=scores,
               paired_differences_bps=diffs, predeclared_screen=signal,
               fraction_of_K_minus_H=frac, next_event_KL_nats=kl, details=details)
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(json.dumps(dict(scores_bps=scores, paired=diffs, signal=signal), indent=2))


if __name__ == "__main__":
    main()
