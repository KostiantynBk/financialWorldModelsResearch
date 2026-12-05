"""Law-free diagnostics after freeze: next-event probability quality on train/validation
tapes, WM calibration, and decision-table action/exposure coverage (unweighted nodes).
Computes NO policy returns."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import mask_prefix  # noqa: E402
from src.models import wm_probs, HMMBelief  # noqa: E402
from src.policies import load_wm, _load_arrays  # noqa: E402
from src.ledger import TARGET_ARR  # noqa: E402


def model_probs(events, kind, obj):
    """(N,7,4) predictive probabilities for every period given its public prefix."""
    N = len(events)
    P = np.zeros((N, 7, 4))
    for t in range(1, 8):
        if kind == "wm":
            P[:, t - 1] = wm_probs(obj, mask_prefix(events, t - 1), t)
        elif kind == "blind":
            P[:, t - 1] = obj
        else:
            for n in range(N):
                P[n, t - 1] = obj.next_event_probs([int(e) for e in events[n, :t - 1]])
    return P


def losses(events, P):
    N = len(events)
    pe = P[np.arange(N)[:, None], np.arange(7)[None, :], events]
    pc = np.where(((events >> 1) & 1) == 0, P[..., 0] + P[..., 1], P[..., 2] + P[..., 3])
    return dict(event_nll_all=float(-np.log(pe).mean()), event_nll_traded=float(-np.log(pe[:, 4:]).mean()),
                cushion_nll_all=float(-np.log(pc).mean()), cushion_nll_traded=float(-np.log(pc[:, 4:]).mean()),
                event_nll_by_period=(-np.log(pe).mean(0)).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    root = Path(ap.parse_args().root)
    caps = root / "capsules"
    tapes = {k: np.load(root / "tapes" / f"{k}.npz")["events"].astype(np.int64) for k in ("train", "val")}
    models = {}
    for s in (0, 1):
        models[f"WM_s{s}"] = ("wm", load_wm(caps / f"WM_s{s}")[0])
    bcfg = json.loads((caps / "BLIND" / "config.json").read_text())
    models["BLIND"] = ("blind", _load_arrays(caps / "BLIND", bcfg)["p"])
    c2 = json.loads((caps / "C2" / "config.json").read_text())
    models["C2_HMM"] = ("hmm", HMMBelief(c2["q"], c2["eps"], c2["p_plus"]))
    out = dict(next_event_quality={}, wm_calibration_val={}, tables={})
    for name, (kind, obj) in models.items():
        out["next_event_quality"][name] = {}
        for split, ev in tapes.items():
            P = model_probs(ev, kind, obj)
            out["next_event_quality"][name][split] = losses(ev, P)
            if kind == "wm" and split == "val":
                pa = (P[..., 0] + P[..., 1]).ravel()
                ya = (((ev >> 1) & 1) == 0).ravel()
                bins = np.minimum((pa * 10).astype(int), 9)
                out["wm_calibration_val"][name] = [
                    dict(bin=[b / 10, (b + 1) / 10], n=int((bins == b).sum()),
                         mean_pred_A=float(pa[bins == b].mean()) if (bins == b).any() else None,
                         freq_A=float(ya[bins == b].mean()) if (bins == b).any() else None)
                    for b in range(10)]
    tabs = {}
    for f in sorted((root / "tables").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            tabs[f.stem] = {k: z[k] for k in z.files}
    for name, t in tabs.items():
        rec = {}
        for k in ("d1", "d2", "d3"):
            a = t[k].ravel().astype(int)
            rec[k] = dict(hold_fraction=float((a == 0).mean()),
                          action_counts=np.bincount(a, minlength=6).tolist(),
                          mean_target_A_when_trading=float(np.nanmean(TARGET_ARR[a[a > 0]])) if (a > 0).any() else None)
        b3 = t["books3"].reshape(-1, 3)
        rec["decision3_book_A_fraction_quantiles"] = np.quantile(b3[:, 1] / b3[:, 1:].sum(1), [0, .1, .5, .9, 1]).tolist()
        rec["decision3_distinct_books"] = int(len({tuple(np.round(b, 12)) for b in b3}))
        out["tables"][name] = rec
    agree = {}
    for arm in ("R", "I", "N", "X", "D"):
        a, b = tabs.get(f"{arm}_s0"), tabs.get(f"{arm}_s1")
        if a is not None and b is not None:
            agree[arm] = {k: float((a[k] == b[k]).mean()) for k in ("d1", "d2", "d3")}
    out["seed_agreement_unweighted_nodes"] = agree
    (root / "logs" / "diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["next_event_quality"], indent=1))


if __name__ == "__main__":
    main()
