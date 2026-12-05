"""Run the invented-data tests, then write PREFIT_LOCK.json once (SHA-256 of source/tests)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCKED = ["README.md", "active_models.py", "fit_q1.py", "lock.py", "uci_core.py",
          "tests/conftest.py", "tests/test_core.py", "tests/test_fit_and_api.py"]


def main() -> None:
    out = HERE / "PREFIT_LOCK.json"
    if out.exists():
        raise SystemExit("PREFIT_LOCK.json already exists; refusing to overwrite")
    if (HERE / "fit_q1").exists():
        raise SystemExit("fit output already exists; a prefit lock must precede the fit")
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                         cwd=HERE, capture_output=True, text=True)
    tail = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
    if res.returncode != 0:
        print(res.stdout, res.stderr)
        raise SystemExit("tests failed; no lock written")
    files = {rel: hashlib.sha256((HERE / rel).read_bytes()).hexdigest() for rel in LOCKED}
    combined = hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    lock = {
        "purpose": "prefit source/test lock before any observed UCI price row was read",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "files": files, "combined_sha256": combined,
        "combined_rule": "sha256 of sorted lines 'relpath\0sha256\n'",
        "tests_passed": True, "pytest_summary": tail,
        "python": sys.version.split()[0],
    }
    out.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    print(json.dumps(lock, indent=1))


if __name__ == "__main__":
    main()
