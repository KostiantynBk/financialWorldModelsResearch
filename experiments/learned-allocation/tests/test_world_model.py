import numpy as np
import torch

from learned_allocation.synthetic import MarketSpec, generate_market
from learned_allocation.world_model import WorldModel, WorldModelConfig, fit_snapshot

CFG = WorldModelConfig(lookback=5, epochs=60, min_fit_sessions=40)


def _X(seed=0, **kw):
    return torch.from_numpy(generate_market(MarketSpec(n_sessions=300, n_stocks=4, seed=seed, **kw)).X)


def test_cutoff_purity_future_cannot_change_fit():
    X = _X()
    s1 = fit_snapshot(X, 150, CFG)
    X2 = X.clone()
    X2[150:] = float("nan")
    X3 = X.clone()
    X3[150:] = 5.0
    assert fit_snapshot(X2, 150, CFG).sha256 == s1.sha256 == fit_snapshot(X3, 150, CFG).sha256
    X4 = X.clone()
    X4[149, 0, 1] += 0.01  # last admissible outcome does matter
    assert fit_snapshot(X4, 150, CFG).sha256 != s1.sha256
    assert int(s1.bank_sessions.max()) == 149


def test_bank_centered_per_name_and_component():
    s = fit_snapshot(_X(body_drift=0.003, lag_body_beta=0.3), 200, CFG)
    assert s.bank.mean(0).abs().max() < 1e-12
    assert s.bank.shape[1:] == (4, 2)


def test_samples_preserve_whole_joint_cross_section():
    s = fit_snapshot(_X(gap_body_corr=0.6), 200, CFG)
    X = _X(gap_body_corr=0.6)
    win = torch.stack([X[200 - 5:200], X[230 - 5:230]])
    g = torch.Generator().manual_seed(0)
    x = s.sample(win, g, mean_shrink=1.0)
    mu, sigma = s.predict(win)
    z = (x - mu) / sigma
    for b in range(2):
        d = (s.bank - z[b]).abs().amax(dim=(1, 2)).argmin()
        assert torch.allclose(s.bank[d], z[b], atol=1e-10)  # all names, gap AND body from one bank session


def test_snapshot_selection_never_uses_anchor_or_later_outcomes():
    X = _X()
    wm = WorldModel.fit_schedule(X, [100, 150, 200], CFG)
    assert wm.snapshot_index_for(99) == -1
    assert wm.snapshot_index_for(100) == 0
    assert wm.snapshot_index_for(199) == 1
    assert wm.snapshot_index_for(260) == 2
    for k in range(90, 280):
        i = wm.snapshot_index_for(k)
        if i >= 0:
            assert int(wm.snapshots[i].bank_sessions.max()) < k


def test_imagine_keeps_recorded_steps_and_unadmissible_rows():
    X = _X()
    wm = WorldModel.fit_schedule(X, [150], CFG)
    anchors = torch.tensor([120, 160, 170, 180])
    L, H = 5, 3
    win = torch.stack([X[k - L:k] for k in anchors])
    real = torch.stack([X[k:k + H] for k in anchors])
    rows = torch.tensor([True, True, False, True])
    g = torch.Generator().manual_seed(0)
    sh, imag = wm.imagine(anchors, win, real, rows, 1, g)
    assert imag.tolist() == [False, True, False, True]  # anchor 120 precedes every cutoff
    assert torch.equal(sh[:, 0], real[:, 0])  # first step recorded and shared
    assert torch.equal(sh[0], real[0]) and torch.equal(sh[2], real[2])
    assert not torch.equal(sh[1, 1:], real[1, 1:])
    g2 = torch.Generator().manual_seed(0)
    sh2, _ = wm.imagine(anchors, win, real, rows, 1, g2)
    assert torch.equal(sh, sh2)  # deterministic; no action enters the simulation


def test_learns_volatility_regimes_on_past():
    mkt = generate_market(MarketSpec(n_sessions=600, n_stocks=6, seed=3, vol_persistence=0.98, vol_of_vol=0.1))
    X = torch.from_numpy(mkt.X)
    s = fit_snapshot(X, 600, WorldModelConfig(lookback=5, epochs=300))
    win = torch.stack([X[t - 5:t] for t in range(6, 600)])
    _, sigma = s.predict(win)
    fitted = sigma[..., 1].mean(-1).numpy()
    true = mkt.vol_scale[6:600]
    assert np.corrcoef(fitted, true)[0, 1] > 0.5


def test_imagine_from_anchor_replaces_all_steps_of_selected_rows():
    X = _X()
    wm = WorldModel.fit_schedule(X, [150], CFG)
    anchors = torch.tensor([160, 170])
    win = torch.stack([X[k - 5:k] for k in anchors])
    real = torch.stack([X[k:k + 2] for k in anchors])
    sh, imag = wm.imagine(anchors, win, real, torch.tensor([True, False]), 0, torch.Generator().manual_seed(1))
    assert imag.tolist() == [True, False]
    assert not torch.equal(sh[0, 0], real[0, 0]) and torch.equal(sh[1], real[1])
