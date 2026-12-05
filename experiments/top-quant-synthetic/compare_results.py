"""Compare two rehearsal result folders (e.g. the 73e622d 'before' run and the current run) from their emitted files.

    python compare_results.py BEFORE_DIR AFTER_DIR [--out results/changes_vs_73e622d.md]

Reports, per arm, whether decisions (informative trace) and metrics (informative + every no-signal tape) changed.
Invented data only; a change is a mechanics fact, not evidence about any strategy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("B", "D", "P", "EW-100", "C-ATTR", "C-FIXED")
KEYS = ("net_log_return", "avg_exposure", "fees", "turnover", "hold_share", "max_drawdown")


def load_trace(d):
    out = {}
    for line in (d / "informative" / "trace.jsonl").read_text().splitlines():
        r = json.loads(line)
        out.setdefault(r["arm"], []).append(r)
    return out


def same(a, b, tol=1e-15):
    return abs(a - b) <= tol


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    lines = [f"# Changes: `{a.before.name}` -> `{a.after.name}` (synthetic rehearsal)", "",
             "Same recipe, models, grids, seeds, splits and tapes. Only differences in emitted files are listed.", ""]
    tb, ta = load_trace(a.before), load_trace(a.after)
    rb = json.loads((a.before / "informative" / "result.json").read_text())
    ra = json.loads((a.after / "informative" / "result.json").read_text())
    mb = json.loads((a.before / "informative" / "manifest.json").read_text())
    ma = json.loads((a.after / "informative" / "manifest.json").read_text())
    lines += ["## Informative tape", "",
              f"- Selected: before {mb['selected']}, after {ma['selected']}.",
              f"- P mean validation equity: before {mb['p_mean_validation_equity']}, after "
              f"{ma['p_mean_validation_equity']}.", "",
              "| Arm | decisions changed (of n) | changed sessions | metrics changed |", "|---|---|---|---|"]
    for arm in ARMS:
        b, x = tb.get(arm, []), ta.get(arm, [])
        diff = [(p["t"], p["action"], q["action"]) for p, q in zip(b, x)
                if p["action"] != q["action"] or p.get("decision_sha256") != q.get("decision_sha256")]
        mc = [k for k in KEYS if not same(rb["metrics"][arm][k], ra["metrics"][arm][k])]
        lines.append(f"| {arm} | {len(diff)} of {len(x)} | "
                     f"{'; '.join(f't={t}: {u} -> {v}' for t, u, v in diff) or '-'} | {', '.join(mc) or 'none'} |")
    sb = json.loads((a.before / "nosignal" / "summary.json").read_text())
    sa = json.loads((a.after / "nosignal" / "summary.json").read_text())
    lines += ["", "## No-signal tapes (before had no per-decision record; metric equality is the test)", "",
              "| Tape | selected before -> after | arms with changed metrics | P exposure before -> after | "
              "D exposure before -> after |", "|---|---|---|---|---|"]
    for b, x in zip(sb["tapes"], sa["tapes"]):
        ch = [arm for arm in ARMS if any(not same(b["arms"][arm][k], x["arms"][arm][k]) for k in KEYS)]
        sel = "same" if b["selected"] == x["selected"] else f"{b['selected']} -> {x['selected']}"
        lines.append(f"| {b['tape']} | {sel} | {', '.join(ch) or 'none'} | "
                     f"{b['arms']['P']['avg_exposure']:.4f} -> {x['arms']['P']['avg_exposure']:.4f} | "
                     f"{b['arms']['D']['avg_exposure']:.4f} -> {x['arms']['D']['avg_exposure']:.4f} |")
    text = "\n".join(lines) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
