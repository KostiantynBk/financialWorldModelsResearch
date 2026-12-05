"""End-to-end CLI on fabricated CSVs only (dates in 2099)."""
import datetime as dt
import json
import subprocess
import sys

import pytest

from conftest import FULL_DATES, HEADER, ROOT, SYMS, synth_rows, weekly_dates, write_csv

RUN = ROOT / "scripts" / "run_demo.py"
_OFFICIAL = json.loads((ROOT / "params_uci2011.json").read_text(encoding="utf-8"))
# Fabricated runs use the official params except the 2099 evaluation-start label.
PARAMS = dict(_OFFICIAL, primary_eval_start_label="2099-04-01",
              expected_snapshot=dict(_OFFICIAL["expected_snapshot"], n_tickers=7, total_rows=175))


def test_official_params_match_protocol():
    assert _OFFICIAL["expected_snapshot"] == dict(
        train_weeks=12, eval_weeks=13, n_tickers=30, total_rows=750,
        exact_header=["date", "stock", "open", "close"])
    assert _OFFICIAL["mom"] == dict(lookback=4, top=5, weight_mode="fixed_slot")
    assert _OFFICIAL["secondary_fullfile_baselines"] == ["CASH", "EWH"]
    assert _OFFICIAL["secondary_first_fill_index"] == 0
    assert _OFFICIAL["primary_eval_start_label"] == "2011-04-01"
    assert _OFFICIAL["fee_bps_per_side"] == 10 and _OFFICIAL["initial_cash"] == 10000


def test_snapshot_counts_and_header_enforced(tmp_path):
    _files(tmp_path)
    (tmp_path / "params.json").write_text(json.dumps(dict(
        PARAMS, expected_snapshot=dict(PARAMS["expected_snapshot"], eval_weeks=12))), encoding="utf-8")
    p = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p.returncode != 0 and "snapshot mismatch" in p.stderr
    assert not (tmp_path / "out").exists()
    # a consistent optional quarter column is fine for the parser but not for the strict snapshot
    rows = synth_rows(SYMS, FULL_DATES, seed=3)
    rows = [r + [str((dt.date.fromisoformat(r[0]).month - 1) // 3 + 1)] for r in rows]
    write_csv(tmp_path / "train.csv", HEADER + ["quarter"], rows[:84])
    write_csv(tmp_path / "eval.csv", HEADER + ["quarter"], rows[84:])
    (tmp_path / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    p = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p.returncode != 0 and "header" in p.stderr

FAKE_CORE = '''
import numpy as np
MIN_WEEKS = 5
def momentum_half(closes):
    w = np.zeros(closes.shape[1])
    w[int(np.argmax(closes[-1] / closes[-2]))] = 0.5
    return w
'''

FAKE_ACTIVE = '''
import hashlib, json
from pathlib import Path
import numpy as np
import uci_core as core
SEEN = []
def load_capsule(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("capsule hash mismatch")
    return json.loads(raw)
def weights(capsule, arm, opens_so_far, closes_so_far, tickers):
    assert list(tickers) == capsule["tickers"]
    assert opens_so_far.shape == closes_so_far.shape
    if closes_so_far.shape[0] < core.MIN_WEEKS:
        return np.zeros(len(tickers))
    if arm == "DIRECT":
        return core.momentum_half(closes_so_far)
    return np.full(len(tickers), capsule["frac"][arm] / len(tickers))
'''

MODEL = '''
import numpy as np
def factory(train_panel):
    assert train_panel.n_weeks == 12            # training weeks only
    def policy(ctx):
        return np.full(len(ctx.symbols), 0.5 / len(ctx.symbols)) if ctx.decision_number == 0 else "HOLD"
    return policy
'''


def _files(tmp_path, dates=FULL_DATES):
    rows = synth_rows(SYMS, dates, seed=3)
    n1 = 12 * len(SYMS)
    write_csv(tmp_path / "train.csv", HEADER, rows[:n1])
    write_csv(tmp_path / "eval.csv", HEADER, rows[n1:])
    (tmp_path / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    (tmp_path / "model.py").write_text(MODEL, encoding="utf-8")


def _run(tmp_path, *extra):
    cmd = [sys.executable, "-I", str(RUN), "--params", str(tmp_path / "params.json"),
           "--train", str(tmp_path / "train.csv"), "--eval", str(tmp_path / "eval.csv"),
           "--out", str(tmp_path / "out"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_end_to_end_fabricated(tmp_path):
    _files(tmp_path)
    p = _run(tmp_path, "--unfrozen-fabricated-test", "--secondary-full",
             "--model", f"HALF={tmp_path / 'model.py'}:factory")
    assert p.returncode == 0, p.stderr
    out = tmp_path / "out"
    finals = json.loads(p.stdout.strip().splitlines()[-1])
    assert set(finals) == {"CASH", "EWH", "MOM", "HALF", "FULL_CASH", "FULL_EWH"}
    assert finals["CASH"] == 10000 and finals["FULL_CASH"] == 10000
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["unfrozen_fabricated_test"] is True and man["eval"]["weeks"] == 13
    s = json.loads((out / "HALF" / "summary.json").read_text())
    assert s["label"] == "primary_eval_window" and abs(s["mean_close_equity_exposure"] - 0.5) < 0.1
    s = json.loads((out / "FULL_EWH" / "summary.json").read_text())
    assert s["label"] == "secondary_fullfile_nonlearned" and s["n_weeks"] == 25
    assert s["first_fill_date"] == FULL_DATES[0].isoformat()   # first available open
    rf = json.loads((out / "review_flags.json").read_text())
    assert set(rf["perturbation_clock_audit"]) == {"CASH", "EWH", "MOM"}
    assert all(v == [] for v in rf["perturbation_clock_audit"].values())
    assert man["primary_first_fill_label"] == FULL_DATES[12].isoformat()
    # refuses to overwrite
    p2 = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p2.returncode != 0 and "exists" in p2.stderr


def test_refuses_without_freeze(tmp_path):
    _files(tmp_path)
    p = _run(tmp_path)
    assert p.returncode != 0 and "freeze" in p.stderr


def test_unfrozen_mode_refuses_real_era_dates(tmp_path):
    _files(tmp_path, dates=weekly_dates(dt.date(2011, 1, 7), 25))
    p = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p.returncode != 0 and "fabricated" in p.stderr
    assert not (tmp_path / "out").exists()


def test_freeze_receipt_match_and_mismatch(tmp_path):
    _files(tmp_path)
    sys.path.insert(0, str(ROOT / "scripts"))
    import freeze  # noqa: E402
    import run_demo  # noqa: E402
    assert freeze.source_hashes() == run_demo.source_hashes()
    good = dict(source_sha256=freeze.source_hashes())
    (tmp_path / "good.json").write_text(json.dumps(good), encoding="utf-8")
    p = _run(tmp_path, "--freeze", str(tmp_path / "good.json"))
    assert p.returncode == 0, p.stderr
    bad = dict(source_sha256=dict(good["source_sha256"], **{"src/uci_ledger/ledger.py": "0" * 64}))
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", str(RUN), "--params", str(tmp_path / "params.json"),
                        "--train", str(tmp_path / "train.csv"), "--eval", str(tmp_path / "eval.csv"),
                        "--out", str(tmp_path / "out_bad"), "--freeze", str(tmp_path / "bad.json")],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "FREEZE MISMATCH" in p.stderr
    assert not (tmp_path / "out_bad").exists()


def _fake_models(tmp_path):
    md = tmp_path / "models"
    md.mkdir()
    (md / "uci_core.py").write_text(FAKE_CORE, encoding="utf-8")
    (md / "active_models.py").write_text(FAKE_ACTIVE, encoding="utf-8")
    cap = md / "capsule.json"
    cap.write_text(json.dumps(dict(tickers=SYMS, frac=dict(REPLAY=0.3, IMAGINE=0.9))),
                   encoding="utf-8")
    import hashlib
    return md, cap, hashlib.sha256(cap.read_bytes()).hexdigest()


def test_active_models_arms_end_to_end(tmp_path):
    _files(tmp_path)
    md, cap, digest = _fake_models(tmp_path)
    p = _run(tmp_path, "--unfrozen-fabricated-test", "--models-dir", str(md),
             "--capsule", str(cap), "--capsule-sha256", digest)
    assert p.returncode == 0, p.stderr
    out = tmp_path / "out"
    finals = json.loads(p.stdout.strip().splitlines()[-1])
    assert set(finals) == {"CASH", "EWH", "MOM", "DIRECT", "REPLAY", "IMAGINE"}
    for arm, frac in (("REPLAY", 0.3), ("IMAGINE", 0.9)):
        s = json.loads((out / arm / "summary.json").read_text())
        assert s["n_target_decisions"] == 13 and abs(s["mean_postfill_equity_exposure"] - frac) < 1e-9
    s = json.loads((out / "DIRECT" / "summary.json").read_text())
    assert abs(s["max_close_single_weight"] - 0.5) < 0.1
    man = json.loads((out / "run_manifest.json").read_text())
    assert set(man["strategy_inputs"]["model_code"]) == {"active_models.py", "uci_core.py"}
    rf = json.loads((out / "review_flags.json").read_text())
    assert rf["perturbation_clock_audit"]["DIRECT"] == []


def test_capsule_hash_mismatch_refused(tmp_path):
    _files(tmp_path)
    md, cap, digest = _fake_models(tmp_path)
    p = _run(tmp_path, "--unfrozen-fabricated-test", "--models-dir", str(md),
             "--capsule", str(cap), "--capsule-sha256", "0" * 64)
    assert p.returncode != 0 and "mismatch" in p.stderr


def test_eval_start_label_enforced(tmp_path):
    _files(tmp_path)
    (tmp_path / "params.json").write_text(
        json.dumps(dict(PARAMS, primary_eval_start_label="2099-05-01")), encoding="utf-8")
    p = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p.returncode != 0 and "eval start" in p.stderr


def test_large_move_flag_reported(tmp_path):
    rows = synth_rows(SYMS, FULL_DATES, seed=3)
    # fabricated 2:1 "split" in BBB from week 15 on (both prices halve)
    for r in rows:
        if r[1] == "BBB" and r[0] >= FULL_DATES[15].isoformat():
            r[2], r[3] = f"{float(r[2]) / 2:.2f}", f"{float(r[3]) / 2:.2f}"
    n1 = 12 * len(SYMS)
    write_csv(tmp_path / "train.csv", HEADER, rows[:n1])
    write_csv(tmp_path / "eval.csv", HEADER, rows[n1:])
    (tmp_path / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    p = _run(tmp_path, "--unfrozen-fabricated-test")
    assert p.returncode == 0 and "large-move" in p.stderr
    man = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert man["review_required"] is True and man["n_large_move_flags"] >= 2
    rf = json.loads((tmp_path / "out" / "review_flags.json").read_text())
    assert {f["symbol"] for f in rf["large_moves"]} == {"BBB"}
    assert {f["to_week"] for f in rf["large_moves"]} == {FULL_DATES[15].isoformat()}
