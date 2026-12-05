"""Q1 fit for DIRECT, REPLAY and IMAGINE (UCI 2011 demonstration) -- archival methods.

The historical study ran this fit exactly once, on one sealed Q1 file, after a pre-fit
hash lock; the original entry point accepted no other input. In this release export
the command-line entry point is DISABLED and fails closed before parsing arguments or
checking, opening or reading any supplied path (see ../README.md). The pure fitting
functions (``load_q1_csv``, ``fit_all``, ``fit_transition``, ``imagined_step``,
``imagined_scores``, ``fit_from_csv``) are kept unchanged so the methodology can be
read and exercised on invented fixtures in tests/. A new real-data fit would need
separate approval, entitled data and a newly frozen protocol.

Methods as run: columns exactly {date, stock, open, close}, all dates before
2011-04-01; refuse if the output directory exists (fit once), if locked source/test
hashes changed, or if the input has other columns or later dates. No network access,
no randomness, float64 throughout.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

import uci_core as core

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "fit_q1"
Q2_START = dt.date(2011, 4, 1)
SPLIT_FLAG = 0.35
REQUIRED_COLUMNS = {"date", "stock", "open", "close"}
SCHEMA_VERSION = "uci-2011-demo-models/1"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ input
def _parse_date(s: str) -> dt.date:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"unparseable date {s!r}")


def _parse_price(s: str) -> float:
    x = float(s.strip().lstrip("$").strip())
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"price must be finite and positive, got {s!r}")
    return x


def load_q1_csv(path) -> dict:
    """Validated (week, ticker) arrays from an allowlisted Q1 CSV."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip() for c in (reader.fieldnames or [])}
        if cols != REQUIRED_COLUMNS:
            raise ValueError(f"columns must be exactly {sorted(REQUIRED_COLUMNS)}, got {sorted(cols)}")
        rows = []
        for r in reader:
            r = {k.strip(): v for k, v in r.items()}
            rows.append((_parse_date(r["date"]), r["stock"].strip(),
                         _parse_price(r["open"]), _parse_price(r["close"])))
    if not rows:
        raise ValueError("empty file")
    dates = sorted({r[0] for r in rows})
    tickers = sorted({r[1] for r in rows})
    if dates[-1] >= Q2_START:
        raise ValueError("Q1 file contains a date on/after 2011-04-01; refusing")
    seen = set()
    di = {d: i for i, d in enumerate(dates)}
    ti = {s: j for j, s in enumerate(tickers)}
    O = np.full((len(dates), len(tickers)), np.nan)
    C = np.full_like(O, np.nan)
    for d, s, o, c in rows:
        if (d, s) in seen:
            raise ValueError(f"duplicate (date, stock) {d} {s}")
        seen.add((d, s))
        O[di[d], ti[s]] = o
        C[di[d], ti[s]] = c
    if np.isnan(O).any() or np.isnan(C).any():
        raise ValueError("incomplete weekly coverage: every week must list every ticker")
    if len(dates) < core.MIN_WEEKS + 2:
        raise ValueError("need at least 7 weeks for two-step episodes from t >= 4")
    return {"dates": [d.isoformat() for d in dates], "tickers": tickers, "opens": O, "closes": C}


def split_flags(dates, tickers, O, C) -> list[dict]:
    """Report (never correct) >35% weekly open/open, close/close or prior-close/next-open moves."""
    flags = []
    for t in range(1, len(dates)):
        for j, s in enumerate(tickers):
            for kind, r in (("open/open", O[t, j] / O[t - 1, j]),
                            ("close/close", C[t, j] / C[t - 1, j]),
                            ("prior-close/next-open", O[t, j] / C[t - 1, j])):
                if abs(r - 1.0) > SPLIT_FLAG:
                    flags.append({"week": dates[t], "stock": s, "kind": kind, "ratio": float(r)})
    return flags


# -------------------------------------------------------------- fitting
def fit_direct(O, C):
    T = C.shape[0]
    ts = list(range(4, T - 2))                       # t >= 4 and t+2 within Q1
    X = np.vstack([core.features_at(O, C, t) for t in ts])
    y = np.concatenate([np.log(O[t + 2] / O[t + 1]) for t in ts])
    return core.ridge_fit(X, y), X, y, ts


def fit_transition(O, C):
    T = C.shape[0]
    ts = list(range(4, T - 1))                       # t >= 4 and t+1 within Q1
    X = np.vstack([core.features_at(O, C, t) for t in ts])
    Y = np.vstack([np.column_stack([np.log(O[t + 1] / C[t]), np.log(C[t + 1] / O[t + 1])])
                   for t in ts])
    model = core.ridge_fit(X, Y)
    n = C.shape[1]
    resid = (Y - core.ridge_predict(model, X)).reshape(len(ts), n, 2)   # uncentered by name
    return model, resid, X, Y, ts


def imagined_step(model, O_hist, C_hist, resid_date):
    """Append one imagined week: conditional centres at the last row + a whole residual date."""
    t = C_hist.shape[0] - 1
    mu = core.ridge_predict(model, core.features_at(O_hist, C_hist, t))   # (n, 2)
    g = mu + resid_date
    o_next = C_hist[t] * np.exp(g[:, 0])
    c_next = o_next * np.exp(g[:, 1])
    return np.vstack([O_hist, o_next]), np.vstack([C_hist, c_next])


def _decider(policy):
    return lambda O_h, C_h: core.policy_weights(policy, C_h)


def recorded_scores(O, C, starts) -> np.ndarray:
    """rec[c, s]: reward of candidate c on the recorded episode starting at starts[s]."""
    out = np.zeros((len(core.CANDIDATES), len(starts)))
    for ci, p in enumerate(core.CANDIDATES):
        dec = _decider(p)
        for si, t in enumerate(starts):
            out[ci, si] = core.two_step_reward(dec, O, C, t)
    return out


def imagined_scores(O, C, starts, model, resid) -> np.ndarray:
    """img[c, s]: mean reward over all ordered residual-date pairs; common paths for every c."""
    D = resid.shape[0]
    out = np.zeros((len(core.CANDIDATES), len(starts)))
    decs = [_decider(p) for p in core.CANDIDATES]
    for si, t in enumerate(starts):
        O0, C0 = O[: t + 1], C[: t + 1]          # real history only through t
        acc = np.zeros(len(core.CANDIDATES))
        for d1, d2 in itertools.product(range(D), range(D)):
            O1, C1 = imagined_step(model, O0, C0, resid[d1])
            O2, C2 = imagined_step(model, O1, C1, resid[d2])
            for ci, dec in enumerate(decs):
                acc[ci] += core.two_step_reward(dec, O2, C2, t)
        out[:, si] = acc / (D * D)
    return out


def fit_all(dates, tickers, O, C):
    """Returns (capsule, summary, arrays). Pure function of the Q1 arrays."""
    T = C.shape[0]
    direct, Xd, yd, ts_d = fit_direct(O, C)
    trans, resid, Xt, Yt, ts_t = fit_transition(O, C)
    starts = list(range(4, T - 2))
    rec = recorded_scores(O, C, starts)
    img = imagined_scores(O, C, starts, trans, resid)
    rec_mean = rec.mean(axis=1)
    img_mean = img.mean(axis=1)
    combined = 0.5 * rec_mean + 0.5 * img_mean
    i_rep = core.select_policy(list(rec_mean))
    i_img = core.select_policy(list(combined))
    names = [core.policy_name(p) for p in core.CANDIDATES]

    def jl(a):
        return np.asarray(a).tolist()

    capsule = {
        "schema": SCHEMA_VERSION,
        "protocol": "experiments/uci-equity-demo/PROTOCOL.md",
        "tickers": list(tickers),
        "q1_week_labels": list(dates),
        "fee_per_dollar_traded": core.FEE,
        "min_history_weeks": core.MIN_WEEKS,
        "DIRECT": {
            "ridge": {"mean": jl(direct["mean"]), "sd": jl(direct["sd"]),
                      "slope": jl(direct["slope"]), "intercept": direct["intercept"]},
            "features": ["log(C_t/C_t-1)", "log(C_t/C_t-4)/4", "log(C_t/O_t)"],
            "target": "log(O_t+2/O_t+1)", "ridge_lambda": core.RIDGE_LAMBDA,
            "hurdle": core.DIRECT_HURDLE, "slots": core.DIRECT_SLOTS,
        },
        "REPLAY": {"policy": core.CANDIDATES[i_rep], "name": names[i_rep], "index": i_rep},
        "IMAGINE": {"policy": core.CANDIDATES[i_img], "name": names[i_img], "index": i_img},
        "TRANSITION_MODEL_AUDIT_ONLY": {
            "mean": jl(trans["mean"]), "sd": jl(trans["sd"]),
            "slope": jl(trans["slope"]), "intercept": jl(trans["intercept"]),
            "outputs": ["log(O_t+1/C_t)", "log(C_t+1/O_t+1)"],
        },
        "candidates": [{"index": i, "name": names[i], **p} for i, p in enumerate(core.CANDIDATES)],
    }
    summary = {
        "q1_weeks": len(dates), "first_week": dates[0], "last_week": dates[-1],
        "n_tickers": len(tickers),
        "split_flags_gt_35pct": split_flags(dates, tickers, O, C),
        "DIRECT": {"signal_weeks": [dates[t] for t in ts_d], "n_rows": int(yd.size),
                   "slope_standardized": jl(direct["slope"]), "intercept": direct["intercept"],
                   "in_sample_rows_above_hurdle":
                       int((core.ridge_predict(direct, Xd) > core.DIRECT_HURDLE).sum())},
        "TRANSITION": {"fit_weeks": [dates[t] for t in ts_t], "n_rows": int(Xt.shape[0]),
                       "residual_dates": int(resid.shape[0]),
                       "slope_standardized": jl(trans["slope"]), "intercept": jl(trans["intercept"])},
        "policy_search": {
            "episode_start_weeks": [dates[t] for t in starts],
            "n_starts": len(starts),
            "distinct_real_weeks_in_recorded_episodes": starts[-1] + 3,
            "generated_branches_per_candidate": len(starts) * resid.shape[0] ** 2,
            "generated_branches_total": len(starts) * resid.shape[0] ** 2 * len(core.CANDIDATES),
            "candidate_names": names,
            "recorded_mean_reward": jl(rec_mean),
            "model_mean_reward": jl(img_mean),
            "imagine_combined_score": jl(combined),
            "recorded_reward_by_start": jl(rec),
            "model_reward_by_start": jl(img),
            "REPLAY_winner": names[i_rep], "IMAGINE_winner": names[i_img],
            "same_policy_selected": i_rep == i_img,
        },
        "note": "In-sample Q1 scores are for audit only; they are not results.",
    }
    arrays = {"direct_X": Xd, "direct_y": yd, "transition_X": Xt, "transition_Y": Yt,
              "transition_residuals": resid, "recorded_rewards": rec, "model_rewards": img,
              "q1_week_labels": np.array(dates), "tickers": np.array(tickers)}
    return capsule, summary, arrays


# --------------------------------------------------------------- driver
def verify_lock(lock_path: Path = HERE / "PREFIT_LOCK.json") -> dict:
    if not lock_path.exists():
        raise SystemExit("PREFIT_LOCK.json missing: refuse to fit")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for rel, h in lock["files"].items():
        if sha256_file(HERE / rel) != h:
            raise SystemExit(f"locked file changed: {rel}")
    if not lock.get("tests_passed"):
        raise SystemExit("lock does not record passing tests")
    return lock


def fit_from_csv(csv_path, out_dir, extra_receipt: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: fit once only, refusing to overwrite")
    data = load_q1_csv(csv_path)
    capsule, summary, arrays = fit_all(data["dates"], data["tickers"], data["opens"], data["closes"])
    out_dir.mkdir(parents=True)
    cap_path = out_dir / "capsule.json"
    cap_path.write_text(json.dumps(capsule, indent=1, sort_keys=True), encoding="utf-8")
    npz_path = out_dir / "fit_arrays.npz"
    np.savez(npz_path, **arrays)
    sum_path = out_dir / "fit_summary.json"
    sum_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    receipt = {
        "input_csv": str(csv_path), "input_csv_sha256": sha256_file(csv_path),
        "capsule_sha256": sha256_file(cap_path), "fit_arrays_sha256": sha256_file(npz_path),
        "fit_summary_sha256": sha256_file(sum_path),
        "python": sys.version.split()[0], "numpy": np.__version__,
        **(extra_receipt or {}),
    }
    (out_dir / "FIT_RECEIPT.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return receipt


BLOCKED_MESSAGE = (
    "fit_q1.py: the historical Q1 fit entry point is disabled in this release export. "
    "The original study fitted once on a single sealed Q1 file under a frozen protocol; "
    "a new real-data fit needs separate approval, entitled data and a new protocol. "
    "Use the invented-fixture tests (python -m pytest tests) to exercise the methods."
)


def main(argv: list[str] | None = None) -> None:
    """Fail closed: no argument parsing, no path check, no file access, no output."""
    raise SystemExit(BLOCKED_MESSAGE)


if __name__ == "__main__":
    main()
