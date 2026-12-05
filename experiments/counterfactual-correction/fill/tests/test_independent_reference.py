"""The independent reference (verify/) agrees with a fixture run of the resid_a stages."""
import importlib.util
from pathlib import Path

import pytest

from resid_a import guards, stage1_fit, stage2a_predict, stage2b_score
from resid_a.receipts import write_exclusive_json
from resid_a.runtime import parse_args

_spec = importlib.util.spec_from_file_location(
    "independent_reference", Path(__file__).resolve().parents[1] / "verify" / "independent_reference.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def test_population_matches_report_values():
    pop = ref.population()
    assert pop["base_mae_shares"] == pytest.approx(6.24, abs=0.005)
    assert pop["full_mae_shares_shared_law"] == pytest.approx(2.08, abs=0.005)
    assert pop["full_mae_shares_independent_law"] == pytest.approx(8.32, abs=0.005)


def test_reference_agrees_with_fixture_run(tmp_path, monkeypatch):
    fake = {"src/fake.py": "0" * 64}
    monkeypatch.setattr(guards, "current_source_hashes", lambda: dict(fake))
    cfg = parse_args(["--run-dir", str(tmp_path / "run")])
    write_exclusive_json(cfg.receipt_dir / "prefit_receipt.json",
                         {"source_hashes": fake, "pytest_passed": True, "run_config": cfg.describe()})
    stage1_fit.run(cfg)
    stage2a_predict.run(cfg)
    stage2b_score.run(cfg)
    assert ref.FIXTURE == {k: getattr(cfg, k) for k in ref.FIXTURE}
    out = ref.compare_run(cfg.run_dir, ref.FIXTURE)
    assert out["checks"] > 40 and out["largest_discrepancy"] < 1e-8
