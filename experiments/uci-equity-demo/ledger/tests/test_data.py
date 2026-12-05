import datetime as dt

import numpy as np
import pytest

from conftest import FULL_DATES, HEADER, SYMS, synth_rows, write_csv
from uci_ledger.data import (DataError, combine_train_eval, load_panel, panel_from_rows,
                             split_quarters)


def test_parse_sorts_weeks_and_symbols(full_rows):
    rows = list(reversed(full_rows))
    p = panel_from_rows(HEADER, rows)
    assert p.symbols == tuple(SYMS)
    assert list(p.dates) == FULL_DATES
    assert p.opens.shape == (25, len(SYMS))
    assert p.quarters[:12] == ("2099Q1",) * 12 and p.quarters[12:] == ("2099Q2",) * 13
    # value lookup matches the row
    d, s, o, c = full_rows[3]
    i, j = p.dates.index(dt.date.fromisoformat(d)), p.symbols.index(s)
    assert p.opens[i, j] == float(o) and p.closes[i, j] == float(c)


def test_arrays_read_only(full_panel):
    with pytest.raises(ValueError):
        full_panel.opens[0, 0] = 1.0


@pytest.mark.parametrize("col", ["next_weeks_open", "next_weeks_close", "high", "volume",
                                 "percent_change_next_weeks_price"])
def test_forbidden_extra_columns(full_rows, col):
    rows = [r + ["1.0"] for r in full_rows]
    with pytest.raises(DataError, match="forbidden"):
        panel_from_rows(HEADER + [col], rows)


@pytest.mark.parametrize("bad", ["$15.82", "0", "0.00", "-1.5", "1e3", "", "nan", "inf"])
def test_bad_prices(full_rows, bad):
    rows = [list(r) for r in full_rows]
    rows[5][2] = bad
    with pytest.raises(DataError):
        panel_from_rows(HEADER, rows)


def test_duplicate_row(full_rows):
    with pytest.raises(DataError, match="duplicate"):
        panel_from_rows(HEADER, full_rows + [full_rows[0]])


def test_missing_symbol_in_one_week(full_rows):
    rows = [r for r in full_rows if not (r[0] == FULL_DATES[15].isoformat() and r[1] == "CCC")]
    with pytest.raises(DataError, match="unbalanced"):
        panel_from_rows(HEADER, rows)


def test_new_symbol_appears_in_q2(full_rows):
    extra = [[d.isoformat(), "ZZZ", "10.00", "10.00"] for d in FULL_DATES[12:]]
    with pytest.raises(DataError, match="unbalanced"):
        panel_from_rows(HEADER, full_rows + extra)


def test_quarter_column(full_rows):
    good = [r + [str((dt.date.fromisoformat(r[0]).month - 1) // 3 + 1)] for r in full_rows]
    p = panel_from_rows(HEADER + ["quarter"], good)
    assert p.n_weeks == 25
    bad = [list(r) for r in good]
    bad[0][4] = "2"
    with pytest.raises(DataError, match="quarter"):
        panel_from_rows(HEADER + ["quarter"], bad)


def test_us_dates_equal_iso(full_rows):
    us = []
    for r in full_rows:
        d = dt.date.fromisoformat(r[0])
        us.append([f"{d.month}/{d.day}/{d.year}"] + r[1:])
    a, b = panel_from_rows(HEADER, full_rows), panel_from_rows(HEADER, us)
    assert a.dates == b.dates and np.array_equal(a.opens, b.opens)


def test_bad_date_and_symbol(full_rows):
    rows = [list(r) for r in full_rows]
    rows[0][0] = "2099/01/09"
    with pytest.raises(DataError):
        panel_from_rows(HEADER, rows)
    rows = [list(r) for r in full_rows]
    rows[0][1] = "aa"
    with pytest.raises(DataError):
        panel_from_rows(HEADER, rows)


def test_missing_column():
    with pytest.raises(DataError, match="missing"):
        panel_from_rows(["date", "stock", "open"], [["2099-01-09", "AAA", "1.0"]])


def test_load_file_and_hash(tmp_path, full_rows):
    f = write_csv(tmp_path / "x.csv", HEADER, full_rows)
    p = load_panel(f)
    assert len(p.source_sha256) == 64 and p.n_weeks == 25


def test_split_and_combine(full_panel):
    tr, ev = split_quarters(full_panel, "2099Q1", "2099Q2")
    assert tr.n_weeks == 12 and ev.n_weeks == 13
    comb, first = combine_train_eval(tr, ev)
    assert first == 12 and comb.dates == full_panel.dates
    assert np.array_equal(comb.closes, full_panel.closes)
    with pytest.raises(DataError, match="strictly after"):
        combine_train_eval(ev, tr)
    with pytest.raises(DataError, match="quarters"):
        split_quarters(full_panel, "2099Q1", "2099Q3")


def test_changed_opportunity_set_between_files():
    q1 = panel_from_rows(HEADER, synth_rows(SYMS, FULL_DATES[:12], seed=1))
    q2 = panel_from_rows(HEADER, synth_rows(SYMS[:-1] + ["ZZZ"], FULL_DATES[12:], seed=2))
    with pytest.raises(DataError, match="opportunity set"):
        combine_train_eval(q1, q2)


def test_large_move_flags_and_eval_start(full_rows):
    from uci_ledger.data import check_eval_start, large_move_flags
    rows = [list(r) for r in full_rows]
    for r in rows:   # fabricated gap: CCC opens week 8 at 2x prior close, then stays
        if r[1] == "CCC" and r[0] >= FULL_DATES[8].isoformat():
            r[2], r[3] = f"{float(r[2]) * 2:.2f}", f"{float(r[3]) * 2:.2f}"
    p = panel_from_rows(HEADER, rows)
    flags = large_move_flags(p, 0.35)
    kinds = {(f["symbol"], f["kind"], f["to_week"]) for f in flags}
    wk = FULL_DATES[8].isoformat()
    assert {("CCC", "close_to_close", wk), ("CCC", "open_to_open", wk),
            ("CCC", "close_to_next_open", wk)} <= kinds
    assert all(f["symbol"] == "CCC" for f in flags)
    assert large_move_flags(panel_from_rows(HEADER, full_rows), 0.35) == []
    tr, ev = split_quarters(panel_from_rows(HEADER, full_rows), "2099Q1", "2099Q2")
    check_eval_start(tr, ev, "2099-04-01")
    for bad in ("2099-03-27", "2099-04-04"):
        with pytest.raises(DataError):
            check_eval_start(tr, ev, bad)
