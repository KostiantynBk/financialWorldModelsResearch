"""Dry-run of stage1 -> stage2 -> stage3 in a temporary run directory (portable fixture mode).

Fixture seeds/sizes only (101-104; 6/4 episodes, 3 groups, 50 bootstrap draws). Never uses the
completed study's seeds or sizes; guard tests check refusals that happen before any RNG.
"""
import json
import os

import pytest

from tb import config as K
from tb import receipts as R
from tb import stage1_fit, stage2_eval, stage3_score
from tb.runmode import OFFICIAL, OFFICIAL_SIZES, RunConfig, assert_authorized, parse_args
from tb.serde import write_json


def _fixture_run(tmp_path):
    cfg = parse_args(["--run-dir", str(tmp_path / "run")])
    os.makedirs(cfg.receipts)
    write_json(cfg.source_receipt, {"source_sha256": R.source_hashes(), "run_config": cfg.describe()})
    return cfg


def test_stage_pipeline_dryrun(tmp_path):
    cfg = _fixture_run(tmp_path)
    assert cfg.mode == "fixture" and (cfg.fit_seed, cfg.eval_groups) == (101, 3)
    stage1_fit.run(cfg)
    with pytest.raises(SystemExit):
        stage1_fit.run(cfg)            # one-shot guard
    stage2_eval.run(cfg)
    with pytest.raises(SystemExit):
        stage2_eval.run(cfg)
    stage3_score.run(cfg)
    res = tmp_path / "run" / "results"
    s = json.load(open(res / "summary.json"))
    assert set(s["gates"]) == {"persistent_only", "general_pilot"}
    assert s["run_config"]["mode"] == "fixture"
    header = open(res / "group_rows.csv").readline().strip().split(",")
    assert "DiD.P-F.ON-OFF.terminal" in header and "MIX.diff.ON-CAL.terminal" in header
    assert len(open(res / "group_rows.csv").read().strip().splitlines()) == 1 + 3


def test_fixture_mode_refuses_official_seed(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED"):
        assert_authorized(RunConfig(run_dir=str(tmp_path), eval_seed=K.EVAL_SEED))


def test_fixture_mode_refuses_official_group_count(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED"):
        assert_authorized(RunConfig(run_dir=str(tmp_path), eval_groups=K.EVAL_GROUPS))


def test_official_mode_requires_protocol(tmp_path):
    cfg = RunConfig(run_dir=str(tmp_path), mode=OFFICIAL, expected_protocol_sha256=K.PROTOCOL_SHA256,
                    **OFFICIAL_SIZES)
    with pytest.raises(SystemExit, match="requires --protocol"):
        assert_authorized(cfg)


def test_released_protocol_does_not_authorize_official_mode(tmp_path):
    released = os.path.join(R.ROOT, "..", "PROTOCOL.md")
    proto = released if os.path.exists(released) else str(tmp_path / "PROTOCOL.md")
    if not os.path.exists(proto):
        open(proto, "w").write("not the frozen protocol\n")
    cfg = RunConfig(run_dir=str(tmp_path / "run"), mode=OFFICIAL, protocol=proto,
                    expected_protocol_sha256=K.PROTOCOL_SHA256, **OFFICIAL_SIZES)
    with pytest.raises(SystemExit, match="PROTOCOL hash mismatch"):
        stage1_fit.run(cfg)
    assert not (tmp_path / "run").exists()


def test_source_receipt_from_other_mode_is_refused(tmp_path):
    cfg = parse_args(["--run-dir", str(tmp_path / "run")])
    os.makedirs(cfg.receipts)
    write_json(cfg.source_receipt, {"source_sha256": R.source_hashes(),
                                    "run_config": dict(cfg.describe(), mode=OFFICIAL)})
    with pytest.raises(SystemExit, match="different mode"):
        stage1_fit.run(cfg)
    assert not os.path.exists(cfg.outputs)
