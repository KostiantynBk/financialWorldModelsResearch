"""Stage 0: run invented-fixture tests and write the write-exclusive prefit receipt.

No study RNG is initialized here. Usage (from src/):
    python -m resid_a.stage0_prefit --run-dir <empty or new directory> [--protocol FILE]
"""
import os
import subprocess
import sys

from .config import PACKAGE_ROOT, TEST_DIR
from .guards import current_source_hashes, env_info, now_utc, verify_protocol
from .receipts import sha256_file, write_exclusive_json
from .runtime import RunConfig, parse_args


def run(cfg: RunConfig):
    proto = verify_protocol(cfg)
    if cfg.run_dir.exists() and any(cfg.run_dir.iterdir()):
        raise SystemExit(f"run directory {cfg.run_dir} is not empty; refusing")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TEST_DIR)],
        cwd=str(PACKAGE_ROOT), env=env, capture_output=True, text=True,
    )
    cfg.receipt_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.receipt_dir / "prefit_pytest_output.txt"
    with open(out_path, "x", encoding="utf-8") as f:
        f.write(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    passed = proc.returncode == 0
    print(proc.stdout[-2000:])
    if not passed:
        raise SystemExit("TESTS FAILED; no prefit receipt written")
    rec = {
        "stage": "prefit",
        "created_utc": now_utc(),
        **proto,
        "run_config": cfg.describe(),
        "source_hashes": current_source_hashes(),
        "pytest_returncode": proc.returncode,
        "pytest_passed": passed,
        "pytest_output_sha256": sha256_file(out_path),
        "env": env_info(),
        "statement": "Implementation, predictor and scorer frozen; validated only on invented fixtures; no study RNG initialized.",
    }
    h = write_exclusive_json(cfg.receipt_dir / "prefit_receipt.json", rec)
    print("prefit_receipt sha256", h)


def main(argv=None):
    run(parse_args(argv, prog="resid_a.stage0_prefit"))


if __name__ == "__main__":
    main()
