"""Release guard (4 Dec 2026): raw price-file import is disabled at both entry points.

Mocked I/O regression: SyntheticPanel.load(...) and `cli --panel ...` must raise
PanelError without opening, stat-ing, reading or even stringifying the given path,
whatever its name. Note: this does not sandbox user plugins (`--policy module:factory`).
"""

import builtins
import contextlib
import io
import json
import os
import pathlib

import pytest

from laeval import PanelError, SyntheticPanel
from laeval.cli import main as cli_main
from laeval.panel import RAW_FILE_IMPORT_DISABLED


class _TrapPath:
    """Path-like sentinel that records any attempt to use it."""

    def __init__(self, log):
        self.log = log

    def __fspath__(self):
        self.log.append("fspath")
        raise AssertionError("path touched")

    def __str__(self):
        self.log.append("str")
        raise AssertionError("path touched")

    __repr__ = __str__


class IOAttempt(Exception):
    pass


_IO_TARGETS = [(builtins, "open"), (io, "open"), (os, "stat"), (os, "open"),
               (os.path, "exists"), (os.path, "isfile"), (json, "load"), (json, "loads"),
               (pathlib.Path, "open"), (pathlib.Path, "read_text"), (pathlib.Path, "read_bytes"),
               (pathlib.Path, "exists"), (pathlib.Path, "stat")]


@contextlib.contextmanager
def no_io():
    """Mock file I/O only inside the block; mocks are undone before pytest reports."""
    calls = []

    def boom(name):
        def f(*a, **k):
            calls.append(name)
            raise IOAttempt(f"I/O attempted via {name}")
        return f

    with pytest.MonkeyPatch.context() as mp:
        for mod, attr in _IO_TARGETS:
            mp.setattr(mod, attr, boom(f"{getattr(mod, '__name__', mod)}.{attr}"))
        yield calls


@pytest.mark.parametrize("name", ["panel.json", "synthetic-only_panel.json", "SYN_invented.json",
                                  "C:/any/where/real_prices.csv", ""])
def test_load_rejects_before_any_io(name):
    with no_io() as calls:
        with pytest.raises(PanelError, match="disabled"):
            SyntheticPanel.load(name)
        with pytest.raises(PanelError, match="disabled"):
            SyntheticPanel.load(pathlib.PurePosixPath(name or "x"))
    assert calls == []


def test_load_never_touches_path_object():
    log = []
    with no_io() as calls:
        with pytest.raises(PanelError):
            SyntheticPanel.load(_TrapPath(log))
    assert log == [] and calls == []


@pytest.mark.parametrize("argv", [
    ["--panel", "invented_panel.json"],
    ["--panel", "synthetic-only.json", "--seed", "1", "--stocks", "3", "--decisions", "4"],
    ["--panel", "x.json", "--learned-run", "some_dir"],
    ["--panel", ""],
])
def test_cli_panel_rejects_before_any_io(argv):
    with no_io() as calls:
        with pytest.raises(PanelError) as ei:
            cli_main(argv)
    assert str(ei.value) == RAW_FILE_IMPORT_DISABLED
    assert calls == []


def test_allowed_sources_still_work():
    from laeval import CashBook, invented_panel, run_book
    p = invented_panel(1, 2, 3)
    q = SyntheticPanel.from_json(p.to_json())  # in-memory fixture path stays available
    assert q.fingerprint() == p.fingerprint()
    assert run_book(q, CashBook())["summary"]["ending_usd"] == "10000"
