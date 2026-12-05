"""Write run logs: decisions, per-stock fills, marks, holdings at each close, summary."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .engine import RunResult


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def write_run(res: RunResult, outdir: str | Path) -> Path:
    out = Path(outdir) / res.name
    out.mkdir(parents=True, exist_ok=False)
    dec_rows = []
    for d in res.decisions:
        row = dict(decision_date=d.decision_date.isoformat() if d.decision_date else "",
                   fill_date=d.fill_date.isoformat(),
                   action=d.action)
        for i, s in enumerate(res.symbols):
            row[f"weight_{s}"] = "" if d.weights is None else float(d.weights[i])
        dec_rows.append(row)
    _write_csv(out / "decisions.csv", dec_rows,
               ["decision_date", "fill_date", "action"] + [f"weight_{s}" for s in res.symbols])
    fill_fields = ["week_index", "fill_date", "decision_date", "symbol", "open_price",
                   "target_weight", "shares_before", "shares_after", "notional_before",
                   "notional_after", "traded_notional", "fee",
                   "filled_weight_of_post_fee_value", "filled_weight_of_pre_fee_value"]
    _write_csv(out / "fills.csv", res.fills, fill_fields)
    _write_csv(out / "marks.csv", res.marks, ["week_index", "date", "kind", "value", "cash", "equity"])
    _write_csv(out / "holdings.csv", res.holdings, list(res.holdings[0].keys()))
    (out / "summary.json").write_text(
        json.dumps(res.summary, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out
