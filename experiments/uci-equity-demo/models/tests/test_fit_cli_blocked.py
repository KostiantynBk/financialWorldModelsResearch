"""Release export: the historical fit CLI must fail closed before touching any path."""
import builtins
import io
import os
import pathlib
import subprocess
import sys

import pytest

import fit_q1

HERE = pathlib.Path(__file__).resolve().parents[1]


def _forbid(*_a, **_k):
    raise AssertionError("blocked CLI touched the filesystem")


@pytest.mark.parametrize("argv", [
    None,
    [],
    ["--train-csv", "q1.csv"],
    ["--train-csv", "q1.csv", "--out", "fit_out"],
    ["--help"],
])
def test_main_fails_closed_without_file_access(argv, tmp_path, monkeypatch):
    if argv:
        argv = [str(tmp_path / a) if a.endswith((".csv", "_out")) else a for a in argv]
    for target, name in [(builtins, "open"), (io, "open"), (os, "stat"), (os, "listdir"),
                         (os, "mkdir"), (pathlib.Path, "exists"), (pathlib.Path, "stat"),
                         (pathlib.Path, "open"), (pathlib.Path, "read_bytes"),
                         (pathlib.Path, "read_text"), (pathlib.Path, "mkdir")]:
        monkeypatch.setattr(target, name, _forbid)
    monkeypatch.setattr(fit_q1, "load_q1_csv", _forbid)
    monkeypatch.setattr(fit_q1, "fit_from_csv", _forbid)
    monkeypatch.setattr(fit_q1, "verify_lock", _forbid)
    with pytest.raises(SystemExit) as exc:
        fit_q1.main(argv)
    monkeypatch.undo()
    assert exc.value.code == fit_q1.BLOCKED_MESSAGE
    assert "disabled" in fit_q1.BLOCKED_MESSAGE
    assert list(tmp_path.iterdir()) == []


def test_script_invocation_is_blocked(tmp_path):
    decoy = tmp_path / "q1.csv"          # never created: a blocked CLI must not care
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    res = subprocess.run([sys.executable, str(HERE / "fit_q1.py"), "--train-csv", str(decoy),
                          "--out", str(tmp_path / "out")],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode != 0
    assert "disabled in this release export" in res.stderr
    assert list(tmp_path.iterdir()) == []
    assert not (HERE / "fit_q1").exists()
