"""Evaluator (fabricated law only), generator, law separation and an end-to-end
determinism smoke run in a temporary directory. Never touches the real tapes or law values."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import evaluate as E
import generate_tapes as G
from freeze import npz_digests
from conftest import ROOT, FAB_LAW
from src.ledger import START_BOOK, apply_returns, event_returns, event_returns_arr, HOLD
from src.models import choose_c1, choose_f
from src.tables import build_table

MIRROR = {0: 0, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}
M = FAB_LAW["magnitude"]


def _rule(fn):
    return lambda p, b, d: [fn([int(x) for x in r[:3 + d]], tuple(bb)) for r, bb in zip(p, b)]


def test_generator_structure(fab_law):
    ev, ret = G.generate(fab_law, 500, 99)
    assert ev.shape == (500, 7) and ev.dtype == np.int8 and set(np.unique(ev)) <= {0, 1, 2, 3}
    assert np.array_equal(ret, event_returns_arr(ev.astype(np.int64), M))
    ev2, _ = G.generate(fab_law, 500, 99)
    assert np.array_equal(ev, ev2)
    degenerate = dict(fab_law, p_switch=0.0, p_cushion_equals_identity=1.0)
    c = (G.generate(degenerate, 200, 3)[0] >> 1) & 1
    assert (c == c[:, :1]).all() and 0 < c[:, 0].mean() < 1


def test_path_probs_normalised(fab_law):
    P = E.path_probs(E.law_model(fab_law))
    assert abs(P.sum() - 1) < 1e-12 and (P >= 0).all()


def test_hold_score_by_direct_enumeration(fab_law):
    P = E.path_probs(E.law_model(fab_law))
    s = E.score(build_table(lambda p, b, d: np.zeros(len(b), int), M), P, M)
    tot = 0.0
    for w in range(256):
        for o5 in range(4):
            for o6 in range(4):
                for o7 in range(4):
                    b = START_BOOK
                    for e in (o5, o6, o7):
                        b = apply_returns(b, event_returns(e, M))
                    tot += P[w, o5, o6, o7] * 1e4 * math.log(sum(b) / 2)
    assert abs(s["score_bps"] - tot) < 1e-9 and s["expected_fees_bps_of_initial"] == 0


def test_k_dominates_controls_and_label_swap(fab_law):
    model = E.law_model(fab_law)
    P = E.path_probs(model)
    sc = lambda t: E.score(t, P, M)["score_bps"]
    K, Mm = sc(E.reference_table(model, M)), sc(E.reference_table(model, M, myopic=True))
    H = sc(build_table(_rule(lambda e, b: HOLD), M))
    F = sc(build_table(_rule(choose_f), M))
    c1 = _rule(lambda e, b: choose_c1(e, b, M))
    C1 = sc(build_table(c1, M))
    assert K >= max(Mm, H, F, C1) - 1e-9
    assert Mm >= H - 1e-9

    def c1_mirror(p, b, d):
        p2 = np.where(p >= 0, p ^ 2, -1)
        return [MIRROR[a] for a in c1(p2, np.asarray(b)[:, [0, 2, 1]], d)]
    assert abs(C1 - sc(build_table(c1_mirror, M))) < 1e-9


def test_screen_logic():
    base = dict(K=10.0, H=0, C1=0, F=0, C2=0, R_s0=2.0, R_s1=2.0, X_s0=2.0, X_s1=2.0,
                N_s0=2.0, N_s1=2.0, D_s0=0, D_s1=0, I_s0=4.0, I_s1=4.0)
    d, sc = E.paired(base)
    assert sc["I_passes"] and not sc["N_passes"] and sc["promising_signal"] and d["I-R"]["mean"] == 2
    assert not E.paired(dict(base, I_s1=2.4))[1]["promising_signal"]          # < 0.5 bp in one seed
    assert not E.paired(dict(base, K=20.0, I_s0=5.0))[1]["promising_signal"]   # 2 < 25% of regret 18
    assert not E.paired(dict(base, N_s0=4.0, N_s1=4.0))[1]["promising_signal"] # N gets same gain
    assert not E.paired(dict(base, X_s0=3.8))[1]["promising_signal"]          # fails vs X


# ------------------------------------------------------------------ separation
LAW_READERS = {"generate_tapes.py", "evaluate.py"}


def test_only_generator_and_evaluator_reference_law():
    for f in list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        t = f.read_text()
        if f.name not in LAW_READERS:
            assert "law.json" not in t and "p_switch" not in t and "p_cushion" not in t, f
            assert "import evaluate" not in t and "from evaluate" not in t, f
            assert "generate_tapes" not in t, f
    import io
    import tokenize
    for f in list((ROOT / "src").glob("*.py")) + [ROOT / "scripts" / "train_all.py"]:
        nums = [float(tok.string) for tok in tokenize.generate_tokens(io.StringIO(f.read_text()).readline)
                if tok.type == tokenize.NUMBER]
        assert not ({0.1, 0.2, 0.8} & set(nums)), f      # no hard-coded law values in learners
    tr = (ROOT / "scripts" / "train_all.py").read_text()
    assert "val.npz" not in tr and '"val"' not in tr


def test_entrypoint_guards():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "authorization" in (r.stderr + r.stdout)
    if (ROOT / "PREFLIGHT_CLEARED.txt").exists():
        pytest.skip("preflight cleared: generator guard test disabled to avoid creating tapes")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_tapes.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "Preflight not cleared" in (r.stderr + r.stdout)
    assert not (ROOT / "tapes").exists()


# ------------------------------------------------------------------ end-to-end smoke (fabricated)
def test_end_to_end_smoke_and_determinism(tmp_path, fab_law):
    roots = []
    for name in ("a", "b"):
        root = tmp_path / name
        (root / "tapes").mkdir(parents=True)
        for split, seed in (("train", 777), ("val", 778)):
            ev, ret = G.generate(fab_law, 40, seed)
            np.savez(root / "tapes" / f"{split}.npz", events=ev, returns=ret)
        cmd = [sys.executable, str(ROOT / "scripts" / "train_all.py"), "--tapes", str(root / "tapes" / "train.npz"),
               "--out", str(root), "--wm-updates", "15", "--rl-updates", "12", "--d-updates", "10"]
        subprocess.run(cmd, check=True, capture_output=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--root", str(root)],
                       check=True, capture_output=True)
        roots.append(root)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "diagnostics.py"), "--root", str(roots[0])],
                   check=True, capture_output=True)
    log = json.loads((roots[0] / "logs" / "train_log.json").read_text())
    assert log["SMOKE_TEST_OVERRIDES"] and set(log["arms"]) == {f"{a}_s{s}" for a in "RINX" for s in (0, 1)}
    assert log["arms"]["I_s0"]["branch_rows"] == 12 * 48 and log["arms"]["R_s0"]["recorded_rows"] == 12 * 96
    caps = sorted(p.name for p in (roots[0] / "capsules").iterdir())
    assert caps == sorted(["BLIND", "C1", "C2", "F", "H", "WM_s0", "WM_s1"] +
                          [f"{a}_s{s}" for a in ("R", "I", "N", "X", "D") for s in (0, 1)])
    da, db = npz_digests(roots[0] / "capsules"), npz_digests(roots[1] / "capsules")
    assert da == db and len(da) == 13
    assert npz_digests(roots[0] / "tables") == npz_digests(roots[1] / "tables")
    diag = json.loads((roots[0] / "logs" / "diagnostics.json").read_text())
    assert set(diag["next_event_quality"]) == {"WM_s0", "WM_s1", "BLIND", "C2_HMM"}
    # frozen-inference adapter reproduces every table entry from (n,3+d) prefixes + table books
    from src.adapter import load_all
    from src.common import warmup_events
    ad = load_all(roots[0] / "capsules")
    assert set(ad) == {"C1", "C2", "F", "H"} | {f"{a}_s{s}" for a in "RINXD" for s in (0, 1)}
    w4 = np.stack(warmup_events(np.arange(256)), axis=1)
    p2 = np.column_stack([np.repeat(w4, 4, 0), np.tile(np.arange(4), 256)])
    p3 = np.column_stack([np.repeat(p2, 4, 0), np.tile(np.arange(4), 1024)])
    for name, a in ad.items():
        with np.load(roots[0] / "tables" / f"{name}.npz") as z:
            t = {k: z[k] for k in z.files}
        assert np.array_equal(a.actions(w4, np.tile([1.0, .5, .5], (256, 1)), 1), t["d1"])
        assert np.array_equal(a.actions(p2, t["books2"].reshape(-1, 3), 2), t["d2"].ravel())
        assert np.array_equal(a.actions(p3, t["books3"].reshape(-1, 3), 3), t["d3"].ravel())
        assert np.array_equal(a.actions(p3, t["books3"].reshape(-1, 3), 3), t["d3"].ravel())  # cached
    with pytest.raises(ValueError):
        ad["R_s0"].actions(np.column_stack([w4, w4[:, :1]]), np.tile([1.0, .5, .5], (256, 1)), 1)
    r = subprocess.run(cmd, capture_output=True, text=True)       # refit refused
    assert r.returncode != 0 and "refusing" in (r.stderr + r.stdout)
