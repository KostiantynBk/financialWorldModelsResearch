"""End-to-end smoke run of stages 1, 2a, 2b in a temporary run directory (portable fixture mode).

Uses only the invented fixture seeds 901/902/903 and tiny sizes (600 training events, 64
evaluation groups, 300 bootstrap draws). Never uses the completed study's seeds or sizes and
never draws its market. Guard tests check refusals that happen before any random generator exists.
"""
import json

import numpy as np
import pytest

from resid_a import config as K
from resid_a import guards, stage1_fit, stage2a_predict, stage2b_score
from resid_a.receipts import write_exclusive_json
from resid_a.runtime import OFFICIAL, RunConfig, assert_authorized, fixture_config, parse_args

FAKE_SRC = {"src/fake.py": "0" * 64}


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "current_source_hashes", lambda: dict(FAKE_SRC))
    cfg = parse_args(["--run-dir", str(tmp_path / "run")])
    assert cfg.mode == "fixture" and (cfg.seed_train, cfg.seed_eval, cfg.seed_boot) == (901, 902, 903)
    write_exclusive_json(cfg.receipt_dir / "prefit_receipt.json",
                         {"source_hashes": FAKE_SRC, "pytest_passed": True, "run_config": cfg.describe()})
    return cfg


def test_stages_end_to_end(sandbox):
    cfg = sandbox
    root = cfg.run_dir
    stage1_fit.run(cfg)
    with pytest.raises(FileExistsError):
        stage1_fit.run(cfg)  # single fit attempt enforced by exclusive marker
    stage2a_predict.run(cfg)
    with pytest.raises(FileExistsError):
        stage2a_predict.run(cfg)
    stage2b_score.run(cfg)
    res = json.loads((root / "eval" / "results.json").read_text())
    # independent recomputation from saved arrays
    with np.load(root / "fit" / "training_factual.npz") as z:
        assert set(z.files) == {"x", "bid", "qty", "paid"}
        x, bid, qty = z["x"], z["bid"], z["qty"]
    with np.load(root / "fit" / "cell_means.npz") as z:
        means = z["means"]
    assert means[1, 1, 0] == pytest.approx(qty[(x == 0) & (bid == 1)].mean())
    with np.load(root / "eval" / "eval_public_inputs.npz") as z:
        xe, lq, lp = z["x"], z["low_qty"], z["low_paid"]
    with np.load(root / "eval" / "eval_predictions_sealed.npz") as z:
        pred = z["pred"]
    with np.load(root / "eval" / "eval_truth.npz") as z:
        truth = z["truth"]
    full_q = means[xe + 1, 1, 0] + lq - means[xe + 1, 0, 0]
    assert np.allclose(pred[2, :, 0], full_q)
    assert np.allclose(lp, 50.0 * lq)
    mae_b = np.abs(pred[0, :, 0] - truth[0, :, 0]).mean()
    mae_f = np.abs(pred[2, :, 0] - truth[0, :, 0]).mean()
    assert res["primary"]["point"] == pytest.approx(mae_b - mae_f)
    assert res["cash_error_identity_max_abs"] < 1e-8
    assert res["feasibility_truth"]["shared"]["coherence_residual_max_abs"] < 1e-9
    assert (root / "receipts" / "run_receipt.json").exists()
    with np.load(root / "eval" / "bootstrap_distributions.npz") as z:
        assert z["draws"].shape[1] == 300


def test_tamper_detection(sandbox):
    cfg = sandbox
    stage1_fit.run(cfg)
    with open(cfg.run_dir / "fit" / "cell_means.npz", "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit):
        stage2a_predict.run(cfg)


# ---- guards: all refusals below happen before any random generator is created ----

def test_fixture_mode_refuses_official_seeds(tmp_path):
    cfg = RunConfig(run_dir=tmp_path, seed_train=K.SEED_TRAIN)
    with pytest.raises(SystemExit, match="REFUSED"):
        assert_authorized(cfg)


def test_fixture_mode_refuses_official_sizes(tmp_path):
    cfg = RunConfig(run_dir=tmp_path, n_train=K.N_TRAIN, n_eval=K.N_EVAL)
    with pytest.raises(SystemExit, match="REFUSED"):
        assert_authorized(cfg)


def test_official_mode_requires_protocol(tmp_path):
    cfg = RunConfig(run_dir=tmp_path, mode=OFFICIAL, seed_train=K.SEED_TRAIN, seed_eval=K.SEED_EVAL,
                    seed_boot=K.SEED_BOOT, n_train=K.N_TRAIN, n_eval=K.N_EVAL, n_boot=K.N_BOOT,
                    expected_protocol_sha256=K.FROZEN_RUN_PROTOCOL_SHA256)
    with pytest.raises(SystemExit, match="requires --protocol"):
        assert_authorized(cfg)


def test_released_protocol_does_not_authorize_official_mode(tmp_path):
    """The sanitized released PROTOCOL.md is not the frozen run file, so its hash is refused."""
    released = K.PACKAGE_ROOT.parent / "PROTOCOL.md"
    proto = released if released.exists() else tmp_path / "PROTOCOL.md"
    if not proto.exists():
        proto.write_text("not the frozen protocol\n")
    cfg = RunConfig(run_dir=tmp_path / "run", mode=OFFICIAL, protocol=proto,
                    expected_protocol_sha256=K.FROZEN_RUN_PROTOCOL_SHA256,
                    seed_train=K.SEED_TRAIN, seed_eval=K.SEED_EVAL, seed_boot=K.SEED_BOOT,
                    n_train=K.N_TRAIN, n_eval=K.N_EVAL, n_boot=K.N_BOOT)
    with pytest.raises(SystemExit, match="PROTOCOL HASH MISMATCH"):
        guards.verify_protocol(cfg)
    assert not (tmp_path / "run").exists()


def test_prefit_receipt_from_other_mode_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "current_source_hashes", lambda: dict(FAKE_SRC))
    cfg = fixture_config(tmp_path / "run")
    other = dict(cfg.describe(), mode=OFFICIAL)
    write_exclusive_json(cfg.receipt_dir / "prefit_receipt.json",
                         {"source_hashes": FAKE_SRC, "pytest_passed": True, "run_config": other})
    with pytest.raises(SystemExit, match="different mode"):
        stage1_fit.run(cfg)
    assert not cfg.marker_dir.exists()
