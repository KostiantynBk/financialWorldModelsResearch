"""The independent reference (verify/) agrees with a fixture run of the tb stages."""
import importlib.util
import os
from pathlib import Path

from tb import receipts as R
from tb import stage1_fit, stage2_eval, stage3_score
from tb.runmode import parse_args, sizes
from tb.serde import write_json

_spec = importlib.util.spec_from_file_location(
    "independent_reference_b", Path(__file__).resolve().parents[1] / "verify" / "independent_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def test_reference_selftest():
    assert "passed" in ref.selftest()


def test_reference_agrees_with_fixture_run(tmp_path):
    cfg = parse_args(["--run-dir", str(tmp_path / "run")])
    os.makedirs(cfg.receipts)
    write_json(cfg.source_receipt, {"source_sha256": R.source_hashes(), "run_config": cfg.describe()})
    stage1_fit.run(cfg)
    stage2_eval.run(cfg)
    stage3_score.run(cfg)
    s = sizes(cfg)
    assert ref.FIXTURE == {k: s[k] for k in ref.FIXTURE}
    out = ref.compare_run(cfg.run_dir, ref.FIXTURE)
    assert out["checks"] >= 40 and out["largest_discrepancy"] < 1e-6
