"""ONE immutable training run (after parent prefit clearance). Refuses to run twice.

python run_once.py --fit FIT.npz --actor ACTOR.npz --lock LOCK.json --lock-sha SHA --clearance "..." \
    --out-dir DIR --archival-official-rerun

Release changes: capsules, marker, log and receipt go to the explicit `--out-dir` (originally the package
directory), and the script refuses to run without `--archival-official-rerun`. A rerun reproduces the
completed study and is NOT authorized by the release; it also needs a lock whose source hashes match.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the capsule tree

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import adapt_policy_np as dep  # noqa: E402
from adaptsel import fitlib  # noqa: E402
from adaptsel.branches import make_draws  # noqa: E402
from adaptsel.config import CONFIG, PLAN_SHA256  # noqa: E402
from adaptsel.hashing import ROOT, sha256_file, source_hashes  # noqa: E402
from adaptsel.replay import replay  # noqa: E402
from adaptsel.train import train_arm  # noqa: E402
from adaptsel.actor_torch import params_hash  # noqa: E402

OUT = CAPSULE = MARKER = LOGF = None  # set from --out-dir in main()
EXAMPLE_EPISODES = (0, 1, 2, 3)
EXAMPLE_DECISIONS = (12, 30, 45, 71)


def load_library(path, E, cfg):
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["close", "open"]:
            raise ValueError(f"{path}: expected exactly open/close arrays, got {z.files}")
        o, c = np.asarray(z["open"], np.float64), np.asarray(z["close"], np.float64)
    if o.shape != (E, cfg.n_sessions, cfg.n_stocks) or c.shape != o.shape:
        raise ValueError(f"{path}: bad shape {o.shape}")
    return o, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--actor", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--lock-sha", required=True)
    ap.add_argument("--clearance", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--archival-official-rerun", action="store_true")
    args = ap.parse_args()
    if not args.archival_official_rerun:
        sys.exit("REFUSED: training on the official libraries needs --archival-official-rerun (not authorized by the release)")
    global OUT, CAPSULE, MARKER, LOGF
    OUT = os.path.abspath(args.out_dir)
    CAPSULE, MARKER, LOGF = (os.path.join(OUT, n) for n in ("capsules", "RUN_STARTED.json", "run_v1.log"))
    cfg = CONFIG
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    # ---- verify lock before touching data or creating anything
    if sha256_file(args.lock) != args.lock_sha:
        sys.exit("lock sha mismatch")
    lock = json.load(open(args.lock, encoding="utf-8"))
    if lock["plan_sha256"] != PLAN_SHA256:
        sys.exit("plan sha mismatch")
    if lock["source_sha256"] != source_hashes():
        sys.exit("source changed since lock")
    if lock["config"] != json.loads(json.dumps(cfg.to_dict())):
        sys.exit("config changed since lock")
    if sha256_file(args.fit) != lock["data"]["fit_sha256"] or sha256_file(args.actor) != lock["data"]["actor_sha256"]:
        sys.exit("training library sha mismatch")
    if os.path.exists(CAPSULE) or os.path.exists(MARKER):
        sys.exit("refusing: a run already started or a capsule exists")
    os.makedirs(OUT, exist_ok=True)
    with open(MARKER, "x", encoding="utf-8") as f:
        json.dump({"started_unix": time.time(), "lock_sha256": args.lock_sha, "clearance": args.clearance}, f, indent=1)
    logf = open(LOGF, "x", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cpu0, wall0 = time.process_time(), time.perf_counter()
    o_f, c_f = load_library(args.fit, lock["data"]["fit_episodes"], cfg)
    o_a, c_a = load_library(args.actor, lock["data"]["actor_episodes"], cfg)

    # ---- fit-library-only estimates (once)
    X_f = dep.price_shocks(o_f, c_f)
    aux = fitlib.fit_aux(X_f)
    S_f = dep.decision_states(X_f, aux)
    world = fitlib.build_world(X_f, S_f, aux, cfg.knn_k, cfg.world_outcome_sessions)
    direct = fitlib.fit_direct(X_f, S_f, aux, cfg.direct_horizon, cfg.direct_ridge_lambda, cfg.direct_fit_decisions,
                               cfg.fee_rate, cfg.direct_solver_iters)
    comp_aux = fitlib.comparator_aux(S_f, (cfg.first_decision, cfg.last_decision))
    log(f"fit: aux {aux}; world M={world.M} K={world.K}; direct n={direct['_n_obs']} r2={direct['_r2_in_sample']:.4g}")
    del o_f, c_f

    # ---- actor library (training only)
    X_a = dep.price_shocks(o_a, c_a)
    S_a = dep.decision_states(X_a, aux)
    F_a = np.full(S_a.shape[:2] + (dep.N_COMMON,), np.nan)
    for t in range(dep.WINDOW, cfg.n_sessions):
        F_a[:, t] = dep.state_features(S_a[:, t], aux)
    for name, arr in (("X_a", X_a), ("S_a", S_a[:, cfg.first_decision:]), ("F_a", F_a[:, cfg.first_decision:])):
        if not np.all(np.isfinite(arr)):
            sys.exit(f"nonfinite {name}")

    results = {}
    for seed in cfg.seeds:
        draws = make_draws(seed, cfg.draw_namespace, X_a.shape[0], cfg.updates, cfg.batch, cfg.first_decision,
                           cfg.last_decision, cfg.horizon)
        if draws["sha256"] != lock["draws_sha256"][str(seed)]:
            sys.exit(f"draw hash mismatch for seed {seed}")
        for arm in cfg.arms:
            r = train_arm(arm, seed, cfg, X_a, S_a, F_a, world if arm != "R" else None, draws, log=log)
            if r["init_hash"] != lock["init_param_sha256"][str(seed)]:
                sys.exit(f"init hash mismatch {arm}{seed}")
            results[r["name"]] = r
            log(f"done {r['name']}: final {r['final_hash'][:16]} cpu {r['cpu_seconds']:.1f}s budget {r['budget']}")

    # ---- matched-budget checks
    matched_keys = ("updates", "rows", "graded_transitions", "optimizer_steps", "scheduled_mask_rows")
    for seed in cfg.seeds:
        b = [results[f"{a}{seed}"]["budget"] for a in cfg.arms]
        for k in matched_keys:
            if len({x[k] for x in b}) != 1:
                sys.exit(f"budget mismatch {seed} {k}")
        if results[f"I{seed}"]["budget"]["replaced_rows"] != results[f"U{seed}"]["budget"]["replaced_rows"]:
            sys.exit("I/U replace count mismatch")

    # ---- export: one evaluator capsule per policy under capsules/<policy_id>/ (atomic rename at the end)
    tmp = os.path.join(OUT, f".capsules_tmp_{os.getpid()}")
    os.makedirs(tmp)
    dep_src = os.path.join(ROOT, "src", "adapt_policy_np.py")
    weights = {n: r["params"] for n, r in results.items()}
    weights["D"] = {k: v for k, v in direct.items() if not k.startswith("_")}
    order = [f"{a}{s}" for a in cfg.arms for s in cfg.seeds] + ["D"]
    policies = {}
    for n in order:
        d = os.path.join(tmp, n)
        os.makedirs(d)
        shutil.copy2(dep_src, os.path.join(d, "policy.py"))
        np.savez(os.path.join(d, "aux.npz"), **{k: np.float64(v) for k, v in aux.items()})
        np.savez(os.path.join(d, "weights.npz"), **weights[n])
        with np.load(os.path.join(d, "weights.npz")) as z:
            w = {k: z[k] for k in z.files}
        policies[n] = dep.DirectPolicy(w, aux, n) if n == "D" else dep.ActorPolicy(w, aux, n)
        if n != "D" and params_hash(policies[n].params) != results[n]["final_hash"]:
            sys.exit(f"exported params differ {n}")
    diag_replay = {}
    for n, pol in policies.items():
        diag_replay[n] = replay(pol, X_a, S_a, cfg)
        log(f"training-library replay {n}: equity {diag_replay[n]['mean_announced_equity']:.4f} "
            f"hold {diag_replay[n]['hold_exact_frac']:.3f} cash {diag_replay[n]['cash_exact_frac']:.3f}")
    for n in order:
        d = os.path.join(tmp, n)
        treatment = n[0] if n != "D" else "D"
        man = {"policy_id": n, "treatment": treatment, "seed": None if n == "D" else int(n[1:]),
               "entry": "policy.py:load", "window": dep.WINDOW,
               "files": {fn: sha256_file(os.path.join(d, fn)) for fn in ("policy.py", "aux.npz", "weights.npz")},
               "training_mean_announced_equity": diag_replay[n]["mean_announced_equity"] if treatment == "I" else None,
               "training_mean_announced_equity_note": (
                   "frozen I replayed on all 240 actor-library (training) episodes, decisions 12..71 from $10k cash"
                   if treatment == "I" else "not an I policy; evaluator's predeclared 50% fallback applies if needed"),
               "params_sha256": results[n]["final_hash"] if n != "D" else None,
               "lock_sha256": args.lock_sha, "plan_sha256": PLAN_SHA256}
        json.dump(man, open(os.path.join(d, "manifest.json"), "w", encoding="utf-8"), indent=1)
    np.savez(os.path.join(tmp, "world_knn_audit.npz"), keys=world.keys * world.key_std + world.key_mean,
             key_mean=world.key_mean, key_std=world.key_std, outcomes=world.outcomes, K=np.int64(world.K))
    aux_est = {
        "training_only_mean_announced_equity": {n: diag_replay[n]["mean_announced_equity"] for n in order},
        "decomposition_fixed_equity_for_I": {f"I{s}": diag_replay[f"I{s}"]["mean_announced_equity"] for s in cfg.seeds},
        "fallback_equity_fraction": cfg.fallback_equity_fraction,
        "comparator_aux": comp_aux,
        "direct_fit": {"n_obs": direct["_n_obs"], "r2_in_sample": direct["_r2_in_sample"], "horizon": cfg.direct_horizon,
                       "ridge_lambda": cfg.direct_ridge_lambda},
        "fit_aux": aux,
    }
    json.dump(aux_est, open(os.path.join(tmp, "auxiliary_estimates.json"), "w", encoding="utf-8"), indent=1)

    # replay examples through the evaluator entry point (actor-library windows, fabricated books)
    loaded = {}
    for n in order:
        spec = importlib.util.spec_from_file_location(f"cap_{n}", os.path.join(tmp, n, "policy.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        loaded[n] = mod.load(os.path.join(tmp, n))
    eps = list(EXAMPLE_EPISODES)
    books_cash = np.array([10_000.0, 4_000.0, 0.0, 9_000.0])
    books_vals = np.array([[0, 0, 0, 0, 0], [1_000, 2_000, 0, 3_000, 0], [2_100, 1_900, 2_000, 2_050, 1_950],
                           [0, 0, 1_000, 0, 0]], dtype=np.float64)
    ex = {"decisions": np.array(EXAMPLE_DECISIONS, dtype=np.int64), "cash": books_cash, "stock_value_prevclose": books_vals,
          "nav_prevclose": books_cash + books_vals.sum(-1)}
    ow, cw = [], []
    for d in EXAMPLE_DECISIONS:
        ow.append(o_a[eps, d - dep.WINDOW:d])
        cw.append(c_a[eps, d - dep.WINDOW:d])
    ex["open_win"], ex["close_win"] = np.stack(ow), np.stack(cw)        # [decision, episode, 12, 5]
    ex["shares"] = books_vals[None] / ex["close_win"][:, :, -1]
    for n in order:
        outs = [loaded[n].act({"open_win": ex["open_win"][i], "close_win": ex["close_win"][i], "cash": books_cash,
                               "stock_value_prevclose": books_vals, "shares": ex["shares"][i],
                               "nav_prevclose": ex["nav_prevclose"]}) for i in range(len(EXAMPLE_DECISIONS))]
        for key in ("keep", "w_cash", "w", "raw", "announced_equity"):
            ex[f"{key}_{n}"] = np.stack([o[key] for o in outs])
        for o in outs:
            if not (np.all(np.isfinite(o["raw"])) and np.all(np.abs(o["w_cash"] + o["w"].sum(-1) - 1) <= 1e-12)):
                sys.exit(f"invalid example output {n}")
    np.savez(os.path.join(tmp, "replay_examples.npz"), **ex)

    report = {
        "policies": {n: {k: r[k] for k in ("arm", "seed", "init_hash", "final_hash", "draws_sha256", "budget",
                                           "history", "diagnostics", "cpu_seconds", "wall_seconds", "world_cpu_seconds")}
                     for n, r in results.items()},
        "training_library_replay_in_sample_not_evaluation": diag_replay,
        "world": {"M": world.M, "K": world.K, "key_mean": world.key_mean.tolist(), "key_std": world.key_std.tolist()},
    }
    json.dump(report, open(os.path.join(tmp, "training_report.json"), "w", encoding="utf-8"), indent=1)

    files = {}
    for dirpath, _, fns in os.walk(tmp):
        for fn in sorted(fns):
            pth = os.path.join(dirpath, fn)
            files[os.path.relpath(pth, tmp).replace(os.sep, "/")] = sha256_file(pth)
    manifest = {
        "plan_sha256": PLAN_SHA256, "lock_sha256": args.lock_sha, "clearance": args.clearance,
        "data": lock["data"], "config": cfg.to_dict(), "files_sha256": dict(sorted(files.items())),
        "policy_param_sha256": {n: r["final_hash"] for n, r in results.items()},
        "init_param_sha256": {n: r["init_hash"] for n, r in results.items()},
        "draws_sha256": {str(s): results[f"R{s}"]["draws_sha256"] for s in cfg.seeds},
        "cpu_seconds_total": time.process_time() - cpu0, "wall_seconds_total": time.perf_counter() - wall0,
        "env": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "platform": platform.platform(),
                "torch_threads": torch.get_num_threads()},
        "inference": "per policy: capsules/<id>/policy.py:load(capsule_dir).act(obs) -> keep, w_cash, w, raw (numpy only)",
    }
    json.dump(manifest, open(os.path.join(tmp, "RUN_MANIFEST.json"), "w", encoding="utf-8"), indent=1)
    if os.path.exists(CAPSULE):
        sys.exit("refusing to overwrite capsules")
    stray = [dp for dp, dn, _ in os.walk(tmp) if "__pycache__" in dn]
    if stray:
        sys.exit(f"unexpected __pycache__ in capsule tree: {stray}")
    finalize = "rename"
    for attempt in range(20):
        try:
            os.rename(tmp, CAPSULE)
            break
        except PermissionError:
            time.sleep(0.5)
    else:
        # transient Windows lock: copy, then verify every file hash against the manifest list
        shutil.copytree(tmp, CAPSULE)
        for rel, h in files.items():
            if sha256_file(os.path.join(CAPSULE, rel)) != h:
                sys.exit(f"copy verification failed for {rel}")
        finalize = f"copytree+verified (temp left at {tmp})"
    log(f"capsule finalize: {finalize}")
    for dirpath, _, fns in os.walk(CAPSULE):
        for fn in fns:
            os.chmod(os.path.join(dirpath, fn), 0o444)
    receipt = {"capsules": CAPSULE, "finalize": finalize, "run_manifest_sha256": sha256_file(os.path.join(CAPSULE, "RUN_MANIFEST.json")),
               "files_sha256": files, "cpu_seconds_total": manifest["cpu_seconds_total"]}
    with open(os.path.join(OUT, "RUN_RECEIPT.json"), "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1)
    log(f"capsules frozen: {CAPSULE} run manifest {receipt['run_manifest_sha256']}")


if __name__ == "__main__":
    main()
