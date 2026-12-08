"""Seal protocol, code, tests and rule digest before any live read. Run: python -I code/seal.py"""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import detector  # noqa: E402

FILES = ["PROTOCOL.md", "code/detector.py", "code/runner.py", "code/test_offline.py", "code/seal.py"]


def h(p):
    with open(os.path.join(ROOT, p), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    seal_dir = os.path.join(ROOT, "seal")
    os.makedirs(seal_dir, exist_ok=True)
    out_path = os.path.join(seal_dir, "SEAL.json")
    if os.path.exists(out_path):
        raise SystemExit("already sealed")
    if os.path.exists(os.path.join(ROOT, "live")):
        raise SystemExit("live directory exists: refusing to seal after any live read")
    t = subprocess.run([sys.executable, "-I", os.path.join(CODE, "test_offline.py")], capture_output=True,
                       text=True, cwd=ROOT)
    log = (t.stdout + t.stderr).replace("\r\n", "\n")
    with open(os.path.join(seal_dir, "test-output.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(log)
    if t.returncode != 0:
        raise SystemExit("offline tests failed; not sealing\n" + log[-2000:])
    seal = {
        "sealed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "assignment_sha256": "92ab4a716b28340d3dadb71da019bd534868125d9bf341e602889cb0aac7b9df",
        "executor": "Claude Max / Opus 5.5 / high, session 261207-soft-moor",
        "files": {p: h(p) for p in FILES},
        "rule_digest": detector.rule_digest(),
        "rules_version": detector.RULES_VERSION,
        "offline_tests": {"returncode": t.returncode, "summary": [ln for ln in log.splitlines()
                                                                    if ln.startswith(("Ran ", "OK", "FAILED"))],
                          "output_sha256": hashlib.sha256(log.encode()).hexdigest(),
                          "python": sys.version.split()[0]},
        "live_reads_before_seal": 0,
        "statement": "Sealed before the daily index or any filing body was read. Rules are generic; no names, "
                     "tickers, product terms, URLs, accessions or CIKs were supplied or embedded.",
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(seal, f, indent=1, sort_keys=True)
    print(json.dumps(seal, indent=1, sort_keys=True))
    print("SEAL.json sha256", h("seal/SEAL.json"))


if __name__ == "__main__":
    main()
