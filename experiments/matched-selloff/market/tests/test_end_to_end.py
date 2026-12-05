"""End-to-end scorer tests with INVENTED fixture capsules written to tmp_path (never study capsules)
and an invented panel (fixture seed 13, G=3)."""

import hashlib
import json
import os
import textwrap

import numpy as np
import pytest

from adaptmkt import comparators as cmp
from adaptmkt import generator as gen
from adaptmkt import run_eval, scorer, stats

POLICY_SRC = textwrap.dedent('''
    import numpy as np

    class P:
        def __init__(self, scale, keep, raw):
            self.scale, self.keep, self.raw = scale, keep, raw

        def act(self, obs):
            assert set(obs) == {"open_win", "close_win", "shares", "cash", "stock_value_prevclose", "nav_prevclose"}
            c = obs["close_win"]
            assert c.shape[1] == WINDOW
            r = c[:, -1, :] / c[:, -2, :] - 1.0
            e = np.clip(1.0 + self.scale * np.minimum(r.mean(axis=1), 0.0), 0.0, 1.0)
            B = c.shape[0]
            w = np.repeat((e / 5.0)[:, None], 5, axis=1)
            out = {"keep": np.full(B, self.keep), "w_cash": 1.0 - e, "w": w}
            if self.raw:
                out["raw"] = np.stack([e, r.mean(axis=1)], axis=1)
            return out

    def load(capsule_dir):
        return P(SCALE, KEEP, RAW)
''')

EVIL_SRC = {
    "net": "import socket\ndef load(d):\n    socket.create_connection(('127.0.0.1', 9))\n",
    "write": "def load(d):\n    open('x.txt', 'w').write('x')\n",
    "peek": "def load(d):\n    open(PEEK, 'rb').read()\n",
}


def make_capsule(root, pid, treatment, seed, scale, keep=0.0, raw=True, window=12, extra=None, src=None):
    d = os.path.join(root, pid)
    os.makedirs(d)
    code = src if src is not None else (f"WINDOW={window}\nSCALE={scale}\nKEEP={keep}\nRAW={raw}\n" + POLICY_SRC)
    with open(os.path.join(d, "policy.py"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(code)
    sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    m = {"policy_id": pid, "treatment": treatment, "seed": seed, "entry": "policy.py:load",
         "window": window, "files": {"policy.py": sha}}
    if extra:
        m.update(extra)
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    return d


@pytest.fixture(scope="module")
def panel():
    return gen.generate_eval_panel(seed=13, G=3)


def test_end_to_end_fixture(tmp_path, panel):
    px, meta = panel
    caps_root = tmp_path / "caps"
    caps_root.mkdir()
    caps = []
    for t, scale in (("R", 5.0), ("I", 20.0), ("U", 0.0)):
        for s in (17, 29):
            extra = {"training_mean_announced_equity": 0.8} if (t == "I" and s == 17) else None
            pid = f"{t}_s{s}"
            caps.append((pid, make_capsule(str(caps_root), pid, t, s, scale + s / 100,
                                           keep=0.25 if s == 29 else 0.0, extra=extra)))
    # D with seed None, exactly as the learner's export writes it (regression: must not crash)
    caps.append(("D", make_capsule(str(caps_root), "D", "D", None, 10.0, raw=False, window=3)))
    out = tmp_path / "out"
    out.mkdir()
    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    summ = run_eval.evaluate(px["open"], px["close"], meta["tau"], caps, {"target_vol": 0.004},
                             str(out), str(forbidden), crosscheck=True, log=lambda *_: None)
    for pid, info in summ["policies"].items():
        assert info["decimal_crosscheck_max_abs"] < 1e-6, pid
        assert info["max_abs_selffinance_residual"] < 1e-7, pid
        pc = info["prefix_checks"]
        assert pc["violations_all5_through_tau"] == 0, pid
        assert pc["violations_shocked_through_tau_plus_1"] == 0, pid
    assert summ["policies"]["fixed_ew_I_s17"]["fixed_equity"] == 0.8
    assert summ["policies"]["fixed_ew_I_s29"]["fallback_50pct_used"] is True
    assert set(summ["screen"]["gates"]) == {
        "I_minus_R_primary_lower90_gt_25", "I_minus_U_primary_lower90_gt_25",
        "mean_mdd_primary_I_minus_R_le_1pp", "oneoff_mean_I_minus_R_ge_minus50"}
    tr = np.load(out / "traces_I_s17.npz")
    assert tr["raw"].shape == (15, 60, 2)
    mt = np.load(out / "traces_matched_ew_I_s17.npz")
    np.testing.assert_allclose(1.0 - mt["w_cash"], np.clip(tr["announced_equity"], 0, 1), atol=1e-12)
    ct = np.load(out / "traces_cash.npz")
    assert np.all(ct["nav_close"] == 10000.0) and np.all(ct["fee"] == 0)
    bt = np.load(out / "traces_bh_ew.npz")
    assert np.all(bt["fee"][:, 1:] == 0) and np.all(bt["fee"][:, 0] > 0)
    with pytest.raises(FileExistsError):
        run_eval.write_new(str(out / "traces_cash.npz"), b"x")
    run_eval.write_report(summ, str(out / "report.md"))


def test_unique_observations_reflect_prefix(tmp_path, panel):
    px, meta = panel
    d = make_capsule(str(tmp_path), "X", "R", 1, 7.0)
    G = 3
    opn = px["open"].reshape(G * 5, 72, 5)
    close = px["close"].reshape(G * 5, 72, 5)
    client = scorer.PolicyClient(d, str(tmp_path / "nothing"))
    try:
        tr = scorer.run_policy(client, opn, close, window=12)
    finally:
        client.close()
    u = tr["unique_obs_per_decision"]
    assert u[0] == G                         # first decision: all 5 branches identical per group
    tmin = int(meta["tau"].min())
    assert np.all(u[: tmin - 12 + 1] == G)   # through decision tau: one obs per group
    assert u[-1] == G * 5


def _host_fails(tmp_path, src_key, forbidden=None):
    src = EVIL_SRC[src_key]
    if forbidden is not None:
        src = src.replace("PEEK", repr(str(forbidden / "secret.npz")))
    d = make_capsule(str(tmp_path), f"evil_{src_key}", "R", 1, 0.0, src=src)
    log = tmp_path / f"host_{src_key}.log"
    with pytest.raises(RuntimeError):
        scorer.PolicyClient(d, str(forbidden if forbidden is not None else tmp_path / "nothing"),
                            log_path=str(log))
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "PermissionError" in text and "blocked" in text, text[-2000:]


def test_host_blocks_network(tmp_path):
    _host_fails(tmp_path, "net")


def test_host_blocks_writes(tmp_path):
    _host_fails(tmp_path, "write")
    assert not (tmp_path / "evil_write" / "x.txt").exists()


def test_host_blocks_scorer_folder(tmp_path):
    forb = tmp_path / "scorer"
    forb.mkdir()
    (forb / "secret.npz").write_bytes(b"labels")
    _host_fails(tmp_path, "peek", forbidden=forb)


def _sibling_capsule(tmp_path, name, hash_helper):
    d = tmp_path / name
    d.mkdir()
    helper = "import numpy as np\nE = 0.5\n"
    (d / "helper.py").write_text(helper, encoding="utf-8", newline="\n")
    np.save(d / "params.npy", np.array([0.3]))
    pol = ("import numpy as np, os\nimport helper\n"
           "class P:\n    def __init__(s, e): s.e = e\n"
           "    def act(s, obs):\n        B = obs['cash'].shape[0]\n"
           "        return {'keep': np.zeros(B), 'w_cash': np.full(B, 1 - s.e), 'w': np.full((B, 5), s.e / 5)}\n"
           "import json\n"
           "def load(d):\n    p = np.load(os.path.join(d, 'params.npy'))\n"
           "    assert json.load(open(os.path.join(d, 'manifest.json')))['window'] == 12\n"
           "    return P(float(p[0]) + 0 * helper.E)\n")
    (d / "policy.py").write_text(pol, encoding="utf-8", newline="\n")
    files = {"policy.py": hashlib.sha256(pol.encode()).hexdigest(),
             "params.npy": hashlib.sha256((d / "params.npy").read_bytes()).hexdigest()}
    if hash_helper:
        files["helper.py"] = hashlib.sha256(helper.encode()).hexdigest()
    (d / "manifest.json").write_text(json.dumps({"policy_id": name, "treatment": "R", "seed": 1,
                                                 "entry": "policy.py:load", "window": 12, "files": files}))
    return str(d)


def test_hashed_sibling_and_params_allowed_unhashed_blocked(tmp_path, panel):
    ok = scorer.PolicyClient(_sibling_capsule(tmp_path, "ok", True), str(tmp_path / "nothing"))
    try:
        px, _ = panel
        tr = scorer.run_policy(ok, px["open"].reshape(15, 72, 5), px["close"].reshape(15, 72, 5))
        assert np.allclose(tr["announced_equity"][:, 0], 0.3)
    finally:
        ok.close()
    log = tmp_path / "bad.log"
    with pytest.raises(RuntimeError):
        scorer.PolicyClient(_sibling_capsule(tmp_path, "bad", False), str(tmp_path / "nothing"),
                            log_path=str(log))
    assert "unhashed capsule file blocked" in log.read_text(encoding="utf-8", errors="replace")


def test_tampered_capsule_rejected(tmp_path):
    d = make_capsule(str(tmp_path), "T", "R", 1, 3.0)
    with open(os.path.join(d, "policy.py"), "a", encoding="utf-8") as fh:
        fh.write("\n# tampered\n")
    with pytest.raises(RuntimeError):
        scorer.PolicyClient(d, str(tmp_path / "nothing"))


def test_invalid_actions_rejected():
    with pytest.raises(scorer.ActionError):
        scorer.validate({"keep": np.array([0.0]), "w_cash": np.array([0.5]), "w": np.full((1, 5), 0.2)}, 1)
    with pytest.raises(scorer.ActionError):
        scorer.validate({"keep": np.array([np.nan]), "w_cash": np.array([1.0]), "w": np.zeros((1, 5))}, 1)
    with pytest.raises(scorer.ActionError):
        scorer.validate({"keep": np.array([0.0]), "w_cash": np.array([1.2]),
                         "w": np.array([[-0.2, 0, 0, 0, 0]])}, 1)


def test_ewma_sigma_scalar_and_no_division():
    rng = np.random.Generator(np.random.PCG64(11))
    c = 100 * np.cumprod(1 + rng.uniform(-0.01, 0.01, size=(2, 30, 5)), axis=1)
    sig = cmp.ewma_sigma(c[:, :20])
    for b in range(2):
        prev = 100.0 * np.ones(5)
        rs = []
        for t in range(20):
            rs.append(np.mean(c[b, t] / prev - 1))
            prev = c[b, t]
        v = np.mean(np.square(rs[:12]))
        for t in range(12, 20):
            v = 0.94 * v + 0.06 * rs[t] ** 2
        assert abs(np.sqrt(v) - sig[b]) < 1e-15
    flat = np.full((1, 15, 5), 100.0)
    assert cmp.VolManagedEW(0.004).equity(flat)[0] == 1.0
    e = cmp.VolManagedEW(1e-6).equity(c[:, :20])
    assert np.all((e > 0) & (e < 1))


def test_stats_bootstrap_and_primary():
    idx = stats.boot_indices(4)
    assert idx.shape == (5000, 4)
    lo, hi = stats.boot_ci(np.array([1.0, 2.0, 3.0, 4.0]), idx)
    assert lo < 2.5 < hi
    g5 = np.arange(20, dtype=float).reshape(4, 5)
    np.testing.assert_array_equal(stats.primary(g5), 0.5 * g5[:, 0] + 0.5 * g5[:, 1])
