"""Print the hand-check matrix: every invented-company fixture, its hand value and the ledger's value.

    python run_fixtures.py                    # table to stdout; exit 1 on any mismatch
    python run_fixtures.py --markdown PATH    # also write the table as Markdown (keep outputs private)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthledger.fixtures import all_checks  # noqa: E402


def fmt(x):
    if isinstance(x, float):
        return f"{x:.12g}"
    return "None" if x is None else str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args(argv)
    checks = all_checks()
    rows = [(c.fixture, c.label, fmt(c.hand), fmt(c.got), "ok" if c.ok else "MISMATCH") for c in checks]
    width = [max(len(r[i]) for r in rows) for i in range(5)]
    for r in rows:
        print("  ".join(v.ljust(w) for v, w in zip(r, width)))
    bad = sum(1 for c in checks if not c.ok)
    print(f"\n{len(checks)} checks, {bad} mismatches")
    if args.markdown:
        lines = ["| Fixture | Check | Hand | Ledger | |", "|---|---|---|---|---|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        args.markdown.write_text("\n".join(lines) + f"\n\n{len(checks)} checks, {bad} mismatches\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
