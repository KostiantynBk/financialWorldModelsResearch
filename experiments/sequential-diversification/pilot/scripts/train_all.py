"""Single training process (PROTOCOL §4-§7). Reads ONLY tapes/train.npz.
No access to law/, the validation tapes, the generator or the evaluator."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import ACTOR_SIZES, CRITIC_SIZES, D_SIZES, WM_SIZES  # noqa: E402
from src.ledger import event_returns_arr  # noqa: E402
from src.models import fit_wm, fit_blind, fit_hmm  # noqa: E402
from src.learners import ARMS, train_arm, fit_d, compute_rule  # noqa: E402
from src.policies import save_capsule, sha256_file  # noqa: E402

SEEDS = (0, 1)


def load_train(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"events", "returns"}:
            raise ValueError(f"unexpected tape keys {z.files}")
        events, returns = z["events"].astype(np.int64), z["returns"]
    mags = np.unique(np.round(np.abs(returns), 15))
    if len(mags) != 1:
        raise ValueError("return magnitude not constant in public tapes")
    m = float(mags[0])
    if not np.allclose(returns, event_returns_arr(events, m), atol=0, rtol=0):
        raise ValueError("returns inconsistent with event codes")
    return events, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", default=str(ROOT / "tapes" / "train.npz"))
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--wm-updates", type=int, default=None, help="tests only")
    ap.add_argument("--rl-updates", type=int, default=None, help="tests only")
    ap.add_argument("--d-updates", type=int, default=None, help="tests only")
    args = ap.parse_args()
    out = Path(args.out)
    caps = out / "capsules"
    if caps.exists() and any(caps.iterdir()):
        sys.exit("capsules/ already populated: refusing to refit (fit once).")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    events, m = load_train(args.tapes)
    log = dict(tapes_sha256=sha256_file(args.tapes), magnitude=m, n_train=int(len(events)),
               python=sys.version, numpy=np.__version__, platform=platform.platform(),
               compute_rule=compute_rule(), arms={}, wm={}, d={})
    smoke = {k: v for k, v in dict(wm=args.wm_updates, rl=args.rl_updates, d=args.d_updates).items() if v}
    if smoke:
        log["SMOKE_TEST_OVERRIDES"] = smoke

    blind = fit_blind(events)
    save_capsule(caps / "BLIND", dict(type="blind", n_rows=int(events.size)), {"p": blind})
    log["blind_p"] = blind.tolist()

    t0 = time.perf_counter()
    hmm = fit_hmm((events >> 1) & 1)
    p_plus = float((events & 1).mean())
    save_capsule(caps / "C2", dict(type="C2", q=hmm["q"], eps=hmm["eps"], p_plus=p_plus,
                                   loglik=hmm["loglik"], iterations=hmm["iterations"], magnitude=m))
    log["c2"] = dict(hmm, p_plus=p_plus, wall_seconds=time.perf_counter() - t0)

    for name in ("H", "F", "C1"):
        save_capsule(caps / name, dict(type=name, magnitude=m))

    for s in SEEDS:
        t0 = time.perf_counter()
        wm_kw = dict(updates=args.wm_updates) if args.wm_updates else {}
        wm = fit_wm(events, s, **wm_kw)
        log["wm"][f"s{s}"] = dict(wall_seconds=time.perf_counter() - t0, sizes=WM_SIZES)
        save_capsule(caps / f"WM_s{s}", dict(type="wm", seed=s, sizes=WM_SIZES),
                     wm.to_npz_dict("wm_"))
        for arm in ARMS:
            kw = dict(updates=args.rl_updates) if args.rl_updates else {}
            actor, critic, diag = train_arm(arm, events, m, s, wm=wm, blind_p=blind, **kw)
            log["arms"][f"{arm}_s{s}"] = diag
            arrays = {**actor.to_npz_dict("actor_"), **critic.to_npz_dict("critic_")}
            save_capsule(caps / f"{arm}_s{s}", dict(type="actor", arm=arm, seed=s,
                                                     actor_sizes=ACTOR_SIZES,
                                                     critic_sizes=CRITIC_SIZES, magnitude=m), arrays)
            print(f"{arm}_s{s}: {diag['updates']} updates, {diag['wall_seconds']:.1f}s", flush=True)
        A = {a: log["arms"][f"{a}_s{s}"] for a in ARMS}
        log.setdefault("paired_checks", {})[f"s{s}"] = dict(
            R_final_params_equals_X_at_checkpoint=(A["R"]["final_params_digest"] ==
                                                   A["X"].get("params_digest_at_checkpoint")),
            anchor_digests_equal_RINX=len({A[a].get("anchor_digest_first_checkpoint") for a in ARMS}) == 1,
            recorded_next_event_digest_R_equals_X=(A["R"].get("next_event_digest_first_checkpoint") ==
                                                   A["X"].get("next_event_digest_first_checkpoint")),
            note="array-content hashes of parameters/anchors, not npz container bytes")
        log.setdefault("compute_summary", {})[f"s{s}"] = dict(
            updates={a: A[a]["updates"] for a in ARMS},
            wall_seconds={a: A[a]["wall_seconds"] for a in ARMS},
            I_wall_including_WM_fit=A["I"]["wall_seconds"] + log["wm"][f"s{s}"]["wall_seconds"],
            X_wall=A["X"]["wall_seconds"],
            note="X matched to I by operation-count proxy (FLOP formula), not wall clock")
        kw = dict(updates=args.d_updates) if args.d_updates else {}
        nets, ddiag = fit_d(events, m, s, **kw)
        log["d"][f"s{s}"] = ddiag
        arrays = {}
        for d, net in nets.items():
            arrays.update(net.to_npz_dict(f"d{d}_"))
        save_capsule(caps / f"D_s{s}", dict(type="D", seed=s, sizes=D_SIZES, magnitude=m), arrays)
        print(f"D_s{s}: {ddiag['wall_seconds']:.1f}s", flush=True)
    log["total_wall_seconds"] = time.perf_counter() - t_all
    (out / "logs" / "train_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
