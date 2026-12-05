import os

import numpy as np
import pytest

from tb import config as K
from tb.score import max_drawdown, mark_series, ci, bootstrap_index, summarize, gates, METRICS
from tb.serde import save_arrays, canonical_json, write_json, sha256_file, array_digest


def test_max_drawdown():
    assert max_drawdown([100, 120, 90, 130, 117]) == pytest.approx(0.25)
    assert max_drawdown([1, 2, 3]) == 0.0
    tr = {"nav_open_pre": np.array([1.0, 4.0]), "nav_open_post": np.array([2.0, 5.0]),
          "nav_close": np.array([3.0, 6.0])}
    assert mark_series(tr, 0.5).tolist() == [0.5, 1, 2, 3, 4, 5, 6]


def test_ci_and_bootstrap():
    idx = bootstrap_index(10, draws=200, seed=101)
    assert idx.shape == (200, 10) and idx.min() >= 0 and idx.max() <= 9
    assert np.array_equal(idx, bootstrap_index(10, draws=200, seed=101))
    x = np.arange(10.0)
    r = ci(x, idx)
    boot = x[idx].mean(1)
    assert r["mean"] == 4.5 and r["lower90"] == np.percentile(boot, 5)


def _fake_rows(G, rng, shift):
    rows = {}
    for br in K.BRANCHES:
        R = {a: {m: rng.normal(size=G) for m in METRICS} for a in K.ALL_ACCOUNTS}
        R["ON"]["terminal"] = R["OFF"]["terminal"] + shift + (5 if br == "P" else 0)
        R["mse"] = {a: rng.random(G) for a in K.ARMS}
        R["changed"] = {"ON_vs_OFF": rng.integers(0, 64, G)}
        rows[br] = R
    return rows


def test_summarize_and_gates():
    rng = np.random.Generator(np.random.PCG64(102))
    idx = bootstrap_index(8, draws=100, seed=103)
    s = summarize(_fake_rows(8, rng, 100.0), idx)
    g = s["gates"]
    assert g["persistent_only"]["passed"] is True     # +105 vs +100 constant, DiD=5>0
    assert s["contrasts"]["DiD_P_minus_F_ON-OFF"]["terminal"]["lower90"] == pytest.approx(5.0)
    s2 = summarize(_fake_rows(8, rng, 0.0), idx)
    assert s2["gates"]["persistent_only"]["passed"] is False
    canonical_json(s)   # serializable, no NaN


def test_serde_deterministic(tmp_path):
    a = {"x": np.arange(12.0).reshape(3, 4), "h": np.array([True, False])}
    m1 = save_arrays(str(tmp_path / "a"), a)
    m2 = save_arrays(str(tmp_path / "b"), a)
    assert m1 == m2
    assert array_digest(a["x"]) == m1["x"]["content_sha256"]
    with pytest.raises(FileExistsError):
        save_arrays(str(tmp_path / "a"), a)
    p = str(tmp_path / "r.json")
    h = write_json(p, {"b": 0.1, "a": [1, 2]}, exclusive=True)
    assert h == sha256_file(p)
    with pytest.raises(FileExistsError):
        write_json(p, {}, exclusive=True)
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
