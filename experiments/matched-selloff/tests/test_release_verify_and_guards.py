"""Release-level tests: independent verifiers agree with the implementations on fabricated data,
and every official entry point refuses to run without an explicit archival opt-in.

Only fabricated tapes / invented seeds (13, 4242, 777) are used. Official seeds appear only in
refusal checks, which stop before any random generator is created.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from adaptmkt import generator as gen
from adaptmkt import ledger_ref, make_libraries, run_eval
from fixtures import fabricated_prices

import feature_equivalence
import independent_core
import verify_law

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEARNER_SRC = os.path.join(HERE, "learner", "src")


def test_independent_core_selftest():
    assert "passed" in independent_core.selftest()


def test_independent_ledger_matches_decimal_reference_on_fabricated_tape():
    o, c = fabricated_prices(E=2, seed=777)
    rng = np.random.default_rng(4242)
    n_dec = 72 - 12
    keep = np.where(rng.random((2, n_dec)) < 0.3, 1.0, rng.random((2, n_dec)))
    sleeve = rng.dirichlet(np.ones(6), size=(2, n_dec))          # [w_cash, w_1..w_5]
    a = np.concatenate([keep[..., None], (1 - keep)[..., None] * sleeve], axis=-1)
    stats = independent_core.account(o, c, a)
    for e in range(2):
        acts = [(float(keep[e, j]), float(sleeve[e, j, 0]), [float(x) for x in sleeve[e, j, 1:]]) for j in range(n_dec)]
        ref = ledger_ref.replay_account(o[e].tolist(), c[e].tolist(), acts, 12)
        nav = np.array([float(r[2]) for r in ref])
        fee = np.array([float(r[3]) for r in ref])
        assert np.max(np.abs(nav - stats["close"][e])) < 1e-6
        assert np.max(np.abs(fee - stats["fee"][e])) < 1e-8


def test_verify_law_on_fabricated_seed_panel():
    px, meta = gen.generate_eval_panel(seed=13, G=96)       # invented seed, study shape
    out = verify_law.verify(px["open"], px["close"], meta["tau"], list(meta["branch_names"]))
    assert out["groups"] == 96 and out["path_prefix_bitwise_checks"] > 0


def test_feature_equivalence_on_fabricated_tape():
    scorer, dep = feature_equivalence.load_modules(os.path.join(HERE, "market", "src"),
                                                   os.path.join(LEARNER_SRC, "adapt_policy_np.py"))
    o, c = fabricated_prices(E=3, seed=4242)
    res = feature_equivalence.audit(o, c, scorer, dep)
    assert res["state_byte_mismatch_decisions"] == 0 and res["lag_byte_mismatch_decisions"] == 0
    assert res["common_feature_byte_mismatch_decisions"] == 0


# ---------------- release guards (all refuse before any RNG) ----------------

@pytest.mark.parametrize("seed", gen.OFFICIAL_SEEDS)
def test_generator_refuses_official_seeds_by_default(seed):
    with pytest.raises(SystemExit, match="REFUSED"):
        gen.generate_training_library(seed, 3)
    with pytest.raises(SystemExit, match="REFUSED"):
        gen.generate_eval_panel(seed, 2)


def test_generator_default_eval_call_is_refused():
    with pytest.raises(SystemExit, match="REFUSED"):
        gen.generate_eval_panel()


def test_market_entry_points_require_archival_flag(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED"):
        make_libraries.main([str(tmp_path), "--confirm-lock", "token"])
    with pytest.raises(SystemExit, match="REFUSED"):
        run_eval.main([str(tmp_path), "--release", "x.json", "--release-sha", "0" * 64])
    assert list(tmp_path.iterdir()) == []


def _run(script, args, tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", os.path.join(LEARNER_SRC, script), *args],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path))


def test_learner_entry_points_require_archival_flag(tmp_path):
    out = tmp_path / "out"
    r = _run("make_lock.py", ["--fit", "f.npz", "--actor", "a.npz", "--tests-log", "t.txt",
                              "--plan", "p.md", "--out-dir", str(out)], tmp_path)
    assert r.returncode != 0 and "REFUSED" in r.stderr
    r = _run("run_once.py", ["--fit", "f.npz", "--actor", "a.npz", "--lock", "l.json", "--lock-sha", "0",
                             "--clearance", "none", "--out-dir", str(out)], tmp_path)
    assert r.returncode != 0 and "REFUSED" in r.stderr
    assert not out.exists()


def test_make_lock_refuses_released_protocol_as_plan(tmp_path):
    out = tmp_path / "out"
    r = _run("make_lock.py", ["--fit", "f.npz", "--actor", "a.npz", "--tests-log", "t.txt",
                              "--plan", os.path.join(HERE, "PROTOCOL.md"), "--out-dir", str(out),
                              "--archival-official-rerun"], tmp_path)
    assert r.returncode != 0 and "plan sha mismatch" in r.stderr
