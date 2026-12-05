"""One-shot external evaluation (ONLY after the navigator's separately hashed release).

Usage:
  python -I src/adaptmkt/run_eval.py <run_dir> --release <release.json> --release-sha <sha256> --archival-official-rerun

Checks (all before generating the severe panel): release file SHA; release says
external_evaluation_released=true, protocol SHA, and names THIS scorer's prefreeze receipt SHA;
every frozen scorer source file still matches that receipt; every capsule manifest SHA matches the
release; results/ does not exist (non-overwriting). Then: generate the panel once (seed 39017),
save it privately, run comparators and capsules, replay every account in the Decimal reference
ledger, compute summaries, prefix checks, paired group bootstrap and the predeclared screen.

Release note: this entry point regenerates or consumes the completed study's official synthetic
artifacts. It refuses to run unless `--archival-official-rerun` is passed explicitly; such a rerun is a
reproduction, not new evidence, and is NOT authorized by the release. Portable checks use the tests.
`evaluate()` itself is portable and is exercised on fabricated panels by the tests.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adaptmkt import comparators as cmp  # noqa: E402
from adaptmkt import generator as gen  # noqa: E402
from adaptmkt import ledger_ref, scorer, stats  # noqa: E402

PROTOCOL_SHA = "c187009e5b88c77d3b8011c6841da08546d99a2b26b8fea978e3cb7a78c50be6"
FROZEN_SOURCES = ("src/adaptmkt/__init__.py", "src/adaptmkt/generator.py", "src/adaptmkt/ledger.py",
                  "src/adaptmkt/ledger_ref.py", "src/adaptmkt/host.py", "src/adaptmkt/comparators.py",
                  "src/adaptmkt/scorer.py", "src/adaptmkt/stats.py", "src/adaptmkt/run_eval.py",
                  "src/adaptmkt/make_libraries.py", "src/adaptmkt/freeze_scorer.py")
TRACE_SPEC = ("keep", "w_cash", "w", "raw(optional)", "announced_equity", "cashweight_prevclose",
              "nav_prevclose", "shares_before", "shares_after", "orders_shares", "stock_before_open",
              "stock_after_open", "stock_close", "fee", "buy_notional", "sell_notional", "turnover",
              "nav_open_pre", "nav_open_post", "nav_close", "cash_after", "exposure_open_post",
              "exposure_close", "hhi_nav_close", "maxw_nav_close", "identity_residual",
              "selffinance_residual", "unique_obs_per_decision", "max_sleeve_sum_residual")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    with open(p, "rb") as fh:
        return sha_bytes(fh.read())


def npz_bytes(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def write_new(path, data: bytes):
    with open(path, "xb") as fh:
        fh.write(data)
    return sha_bytes(data)


def load_capsule_meta(path):
    with open(os.path.join(path, "manifest.json"), "rb") as fh:
        b = fh.read()
    m = json.loads(b.decode("utf-8"))
    w = int(m.get("window", 12))
    if not 1 <= w <= 12:
        raise ValueError(f"capsule window must be 1..12, got {w}")
    if m.get("treatment") not in ("R", "I", "U", "D"):
        raise ValueError(f"unknown treatment {m.get('treatment')}")
    return m, sha_bytes(b), w


def reference_crosscheck(opn, close, tr):
    """Replay every account's recorded actions in the Decimal ledger; max |diff| of NAV marks/fees."""
    worst = 0.0
    for b in range(opn.shape[0]):
        acts = [(tr["keep"][b, j], tr["w_cash"][b, j], tr["w"][b, j]) for j in range(scorer.NDEC)]
        ref = ledger_ref.replay_account(opn[b], close[b], acts, scorer.K0)
        for j, (vpre, vpost, vc, fee) in enumerate(ref):
            for got, exp in ((tr["nav_open_pre"][b, j], vpre), (tr["nav_open_post"][b, j], vpost),
                             (tr["nav_close"][b, j], vc), (tr["fee"][b, j], fee)):
                worst = max(worst, abs(float(got) - float(exp)))
    return worst


def evaluate(opn_g, close_g, tau, capsules, params, outdir, forbidden_root, crosscheck=True, log=print):
    """opn_g/close_g [G,5,72,5]; capsules: list of (policy_id, path). Writes into outdir."""
    G = opn_g.shape[0]
    opn = opn_g.reshape(G * 5, gen.T, gen.N)
    close = close_g.reshape(G * 5, gen.T, gen.N)
    tau_acc = np.repeat(np.asarray(tau, dtype=np.int64), 5)
    runs, info = {}, {}

    def record(pid, tr, meta):
        h = write_new(os.path.join(outdir, f"traces_{pid}.npz"), npz_bytes(**tr))
        meta = dict(meta, traces_sha256=h)
        if crosscheck:
            meta["decimal_crosscheck_max_abs"] = reference_crosscheck(opn, close, tr)
        meta["max_abs_identity_residual"] = float(np.abs(tr["identity_residual"]).max())
        meta["max_abs_selffinance_residual"] = float(np.abs(tr["selffinance_residual"]).max())
        meta["prefix_checks"] = stats.prefix_checks(tr, tau)
        runs[pid], info[pid] = tr, meta
        log(f"scored {pid}")

    for comp in (cmp.Cash(), cmp.BuyHoldEW(), cmp.VolManagedEW(params["target_vol"])):
        record(comp.name, scorer.run_policy(comp, opn, close, isolated=False), {"kind": "comparator"})
    caps = []
    for pid, path in capsules:
        m, msha, w = load_capsule_meta(path)
        if m.get("policy_id") != pid:
            raise ValueError(f"policy_id mismatch {pid} vs {m.get('policy_id')}")
        t0 = time.time()
        client = scorer.PolicyClient(path, forbidden_root, log_path=os.path.join(outdir, f"host_{pid}.log"))
        try:
            if client.manifest_sha256 != msha:
                raise ValueError("host saw a different manifest")
            tr = scorer.run_policy(client, opn, close, window=w, dedup=True, isolated=True)
            calls = client.calls
        finally:
            client.close()
        record(pid, tr, {"kind": "capsule", "treatment": m["treatment"], "seed": m.get("seed"),
                         "window": w, "manifest_sha256": msha, "inference_calls": calls,
                         "seconds": round(time.time() - t0, 2)})
        caps.append((pid, m))
    for pid, m in caps:
        if m["treatment"] != "I":
            continue
        record(f"matched_ew_{pid}", scorer.run_policy(
            cmp.MatchedEW(f"matched_ew_{pid}", runs[pid]["announced_equity"]), opn, close, isolated=False),
            {"kind": "decomposition", "paired_with": pid})
        te = m.get("training_mean_announced_equity")
        fallback = te is None
        mval = 0.5 if fallback else float(te)
        if not 0.0 <= mval <= 1.0:
            raise ValueError("training mean equity outside [0,1]")
        record(f"fixed_ew_{pid}", scorer.run_policy(cmp.FixedEW(f"fixed_ew_{pid}", mval), opn, close,
                                                    isolated=False),
               {"kind": "decomposition", "paired_with": pid, "fixed_equity": mval,
                "fallback_50pct_used": fallback})

    idx = stats.boot_indices(G)
    bb = {pid: stats.by_branch(stats.episode_summary(tr, tau_acc), G) for pid, tr in runs.items()}
    treat = {}
    for pid, m in caps:
        sd = m.get("seed")
        if sd is None and m["treatment"] != "D":
            raise ValueError(f"{pid}: R/I/U capsules need an integer seed for pairing")
        treat.setdefault(m["treatment"], []).append((-1 if sd is None else int(sd), pid))
    for t in treat:
        treat[t].sort()
    summary = {"G": G, "branches": list(stats.BR), "policies": info,
               "describe": {pid: stats.describe([bb[pid]]) for pid in bb}}
    if all(t in treat for t in ("I", "R", "U")):
        seeds = [s for s, _ in treat["I"]]
        for t in ("R", "U"):
            if [s for s, _ in treat[t]] != seeds:
                raise ValueError("I/R/U seeds not paired")
        I = [bb[p] for _, p in treat["I"]]
        R = [bb[p] for _, p in treat["R"]]
        U = [bb[p] for _, p in treat["U"]]
        summary["treatment_describe"] = {t: stats.describe([bb[p] for _, p in treat[t]]) for t in treat}
        summary["screen"] = stats.screen(I, R, U, idx)
        comps = {"cash": [bb["cash"]], "bh_ew": [bb["bh_ew"]], "volew": [bb["volew"]],
                 "matched_ew": [bb[f"matched_ew_{p}"] for _, p in treat["I"]],
                 "fixed_ew": [bb[f"fixed_ew_{p}"] for _, p in treat["I"]]}
        if "D" in treat:
            dl = [bb[p] for _, p in treat["D"]]
            comps["D"] = dl if len(dl) == 1 else [{k: np.mean([x[k] for x in dl], axis=0) for k in dl[0]}]
        summary["I_vs_comparators_final_nav"] = {c: stats.contrast(I, v, "final_nav", idx)
                                                 for c, v in comps.items()}
        summary["I_minus_R_postshock_pnl"] = stats.contrast(I, R, "postshock_pnl", idx)
        summary["I_minus_U_postshock_pnl"] = stats.contrast(I, U, "postshock_pnl", idx)
    return summary


def write_report(summary, path):
    L = ["# Matched selloff pilot — external evaluation (synthetic, invented law)", "",
         "Hidden labels used only after all actions were produced. Whole groups (not stocks, seeds or forks) "
         "are the resampling unit. Conditional on these training draws; not real market uncertainty.", "",
         "| policy | P | O | C | P0 | O0 | primary(P/O) | mean MDD primary | fees primary |",
         "|---|---|---|---|---|---|---|---|---|"]
    for pid, d in summary["describe"].items():
        f = d["final_nav"]
        L.append(f"| {pid} | " + " | ".join(f"{f[b]:,.2f}" for b in stats.BR) +
                 f" | {f['primary']:,.2f} | {100*d['mdd_frac']['primary']:.2f}% | {d['fees']['primary']:,.2f} |")
    if "screen" in summary:
        s = summary["screen"]
        L += ["", "## Predeclared screen", ""]
        for k in ("I_minus_R", "I_minus_U"):
            c = s[k]
            L.append(f"- {k}: mean {c['primary_mean']:+.2f} $/10k, 90% CI [{c['primary_ci90'][0]:+.2f}, "
                     f"{c['primary_ci90'][1]:+.2f}], per-seed {['%+.2f' % x for x in c['per_seed_primary_mean']]}, "
                     "branches " + ", ".join(f"{b} {v:+.2f}" for b, v in c['branch_means'].items()))
        L.append(f"- mean MDD primary I {100*s['mean_mdd_primary_I']:.3f}% vs R {100*s['mean_mdd_primary_R']:.3f}%")
        L.append(f"- gates: {s['gates']}")
        L.append(f"- demonstrated added benefit: **{s['demonstrated_added_benefit']}**")
        L += ["", "## I vs comparators (final NAV, primary mixture)", ""]
        for c, v in summary["I_vs_comparators_final_nav"].items():
            L.append(f"- I − {c}: {v['primary_mean']:+.2f} [{v['primary_ci90'][0]:+.2f}, {v['primary_ci90'][1]:+.2f}]")
    with open(path, "x", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv):
    if "--archival-official-rerun" not in argv:
        raise SystemExit("REFUSED: the official evaluation panel needs --archival-official-rerun (not authorized by the release)")
    argv = [a for a in argv if a != "--archival-official-rerun"]
    root = os.path.abspath(argv[0])
    args = dict(zip(argv[1::2], argv[2::2]))
    rel_path, rel_sha = args["--release"], args["--release-sha"]
    if sha_file(rel_path) != rel_sha:
        raise SystemExit("release SHA mismatch")
    with open(rel_path, "rb") as fh:
        release = json.loads(fh.read().decode("utf-8"))
    if release.get("external_evaluation_released") is not True:
        raise SystemExit("evaluation not released")
    if release.get("protocol_sha256") != PROTOCOL_SHA:
        raise SystemExit("protocol mismatch")
    pre_path = os.path.join(root, "receipts", "scorer_prefreeze.json")
    if release.get("scorer_prefreeze_receipt_sha256") != sha_file(pre_path):
        raise SystemExit("release does not name this scorer prefreeze receipt")
    with open(pre_path, "rb") as fh:
        pre = json.loads(fh.read().decode("utf-8"))
    for rel, h in pre["source_sha256"].items():
        if sha_file(os.path.join(root, rel)) != h:
            raise SystemExit(f"frozen source changed: {rel}")
    params = pre["comparator_params"]
    capsules = []
    for c in release["capsules"]:
        _, msha, _ = load_capsule_meta(c["path"])
        if msha != c["manifest_sha256"]:
            raise SystemExit(f"capsule manifest SHA mismatch: {c['policy_id']}")
        capsules.append((c["policy_id"], c["path"]))
    outdir = os.path.join(root, "results")
    os.mkdir(outdir)                       # FileExistsError if already run: never overwrite
    t0 = time.time()
    px, meta = gen.generate_eval_panel(gen.SEED_EVAL, gen.G_EVAL, allow_official=True)
    panel_sha = write_new(os.path.join(outdir, "eval_panel.npz"),
                          npz_bytes(open=px["open"], close=px["close"], tau=meta["tau"], A=meta["A"],
                                    branch_names=meta["branch_names"]))
    price_sha = hashlib.sha256(np.ascontiguousarray(px["open"]).tobytes() +
                               np.ascontiguousarray(px["close"]).tobytes()).hexdigest()
    summary = evaluate(px["open"], px["close"], meta["tau"], capsules, params, outdir, root)
    summary["provenance"] = {
        "protocol_sha256": PROTOCOL_SHA, "release_sha256": rel_sha,
        "scorer_prefreeze_sha256": release["scorer_prefreeze_receipt_sha256"],
        "eval_panel_file_sha256": panel_sha, "eval_price_bytes_sha256": price_sha,
        "capsule_manifest_sha256": {c["policy_id"]: c["manifest_sha256"] for c in release["capsules"]},
        "numpy": np.__version__, "python": sys.version.split()[0], "seconds": round(time.time() - t0, 1),
    }
    data = json.dumps(summary, indent=2, default=float).encode("utf-8")
    sum_sha = write_new(os.path.join(outdir, "summary.json"), data)
    write_report(summary, os.path.join(outdir, "report.md"))
    receipt = dict(summary["provenance"], summary_sha256=sum_sha,
                   report_sha256=sha_file(os.path.join(outdir, "report.md")),
                   traces={p: v["traces_sha256"] for p, v in summary["policies"].items()})
    write_new(os.path.join(outdir, "run_receipt.json"), json.dumps(receipt, indent=2).encode("utf-8"))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
