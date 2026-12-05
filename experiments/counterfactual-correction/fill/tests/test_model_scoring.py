"""Invented fixtures only: cell-mean fit, predictor algebra, common-noise fixture, scorer, receipts."""
import inspect

import numpy as np
import pytest

from resid_a.config import PRICE_HIGH
from resid_a.model import fit_cell_means, predict
from resid_a.receipts import write_exclusive_json
from resid_a.scoring import (bootstrap_all, ci90, coherent_cash, errors, feasibility, gate,
                             point_metrics)


def test_fit_cell_means_hand_fixture():
    x = np.array([-1, -1, 0, 0, 1, 1, -1, 0, 1, 1])
    bid = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    qty = np.array([20., 50, 30, 60, 40, 70, 22, 64, 44, 80])
    paid = qty * 50.0
    m, c = fit_cell_means(x, bid, qty, paid)
    assert m.shape == (3, 2, 2) and c.tolist() == [[2, 1], [1, 2], [2, 2]]
    assert m[0, 0, 0] == 21 and m[1, 1, 0] == 62 and m[2, 1, 0] == 75 and m[2, 0, 1] == 2100


def test_fit_rejects_empty_cell():
    with pytest.raises(ValueError):
        fit_cell_means([0, 0], [0, 1], [1., 2.], [50., 100.])


def test_predictor_signature_is_restricted():
    assert list(inspect.signature(predict).parameters) == ["x", "low_qty", "low_paid", "means"]


def _true_means():
    m = np.zeros((3, 2, 2))
    for xi, xv in enumerate((-1, 0, 1)):
        m[xi, 0] = [35 + 5 * xv, 50 * (35 + 5 * xv)]
        m[xi, 1] = [65 + 5 * xv, 50 * (35 + 5 * xv) + PRICE_HIGH * 30]
    return m


def test_full_share_common_noise_fixture_is_exact():
    # every event has W = U (fully common noise); with population means FULL is exact, BASE is not
    x = np.array([-1, 0, 1, 1, -1]); U = np.array([-12, 3, 12, -5, 7])
    L = 35 + 5 * x + U; T = 65 + 5 * x + U
    pred = predict(x, L.astype(float), 50.0 * L, _true_means())
    truth_q = T; truth_p = 50.0 * L + PRICE_HIGH * (T - L)
    assert np.allclose(pred[2, :, 0], truth_q, atol=1e-12)
    assert np.allclose(pred[2, :, 1], truth_p, atol=1e-9)
    assert np.allclose(pred[0, :, 0], 65 + 5 * x)
    assert np.allclose(pred[1, :, 0], 65 + 5 * x + 0.5 * U)


def test_predictor_algebra_and_no_clipping():
    m = np.zeros((3, 2, 2)); m[1, 0] = [10., 500.]; m[1, 1] = [99., 4990.]
    pred = predict(np.array([0]), np.array([30.]), np.array([1500.]), m)
    assert pred[:, 0, 0].tolist() == [99., 109., 119.]          # FULL exceeds 100: not clipped
    assert pred[:, 0, 1].tolist() == [4990., 5490., 5990.]


def test_errors_metrics_and_bootstrap_hand():
    pred = np.zeros((3, 4, 2)); pred[1] = 1.0; pred[2] = 2.0
    truth = np.zeros((2, 4, 2)); truth[0, :, 0] = [2, 2, 2, 2]; truth[1, :, 0] = [0, 0, 0, 4]
    err = errors(pred, truth)
    assert err.shape == (2, 3, 4, 2)
    pm = point_metrics(err)
    assert pm["MAE"][0, :, 0].tolist() == [2.0, 1.0, 0.0]
    assert pm["RMSE"][1, 0, 0] == pytest.approx(2.0)
    idx = np.array([[0, 1, 2, 3], [3, 3, 3, 3], [0, 0, 0, 0]])
    stats, boots = bootstrap_all(err, idx)
    assert boots["MAE_reduction/shared/qty/BASE-FULL"].tolist() == [2.0, 2.0, 2.0]
    # independent law, BASE-FULL per group: |0|-|2|, -2, -2, |-4|-|-2| = 2  -> draws -1, 2, -2
    assert boots["MAE_reduction/independent/qty/BASE-FULL"].tolist() == [-1.0, 2.0, -2.0]
    c = stats["MAE_reduction_contrast_shared_minus_independent/qty/BASE-FULL"]
    assert c["point"] == pytest.approx(3.0)
    assert boots["RMSE/independent/qty/BASE"].tolist() == pytest.approx([2.0, 4.0, 0.0])


def test_ci90_percentile():
    lo, hi = ci90(np.arange(101.0))
    assert (lo, hi) == (5.0, 95.0)


def _stats(q, p, iq=1.0, ip=1.0):
    s = {"MAE_reduction/shared/qty/BASE-FULL": {"point": q, "lower90": q, "upper90": q},
         "MAE_reduction/shared/paid/BASE-FULL": {"point": p, "lower90": p, "upper90": p},
         "MAE_reduction/independent/qty/BASE-FULL": {"point": iq, "lower90": iq, "upper90": iq},
         "MAE_reduction/independent/paid/BASE-FULL": {"point": ip, "lower90": ip, "upper90": ip}}
    return s


def test_gate_strict_boundaries():
    assert gate(_stats(1.0001, 50.01))["material_prediction_gain_shared"]
    assert not gate(_stats(1.0, 60))["material_prediction_gain_shared"]
    assert not gate(_stats(2.0, 50.0))["material_prediction_gain_shared"]
    g = gate(_stats(2, 100, iq=-1, ip=-50))
    assert g["independent_law_FULL_deteriorates_vs_BASE_point_qty"]
    assert g["independent_law_FULL_worse_upper90_below_zero_paid"]


def test_feasibility_and_coherence():
    x = np.array([0, 0, 0, 1]); L = np.array([40, 40, 40, 52])
    q = np.array([70.0, 39.0, 101.0, 60.5])
    p = coherent_cash(L, q); p[1] += 5.001
    f = feasibility(q, p, x, L)
    assert f["n_qty_below_factual_low_L"] == 1 and f["n_qty_below_L_plus_6"] == 1
    assert f["n_qty_above_100"] == 1 and f["n_qty_noninteger"] == 1
    assert f["n_qty_outside_T_support_given_x"] == 2  # 39 and 101 outside [53,77]
    assert f["coherence_residual_max_abs"] == pytest.approx(5.001)
    assert f["coherence_residual_mean_abs_share_equiv"] == pytest.approx(5.001 / 4 / 50.01)
    # truth-like inputs are fully feasible and coherent
    qt = np.array([70.0, 53.0, 77.0, 58.0])  # inside T support given x and >= L+6
    ft = feasibility(qt, coherent_cash(L, qt), x, L)
    assert ft["coherence_residual_max_abs"] < 1e-9
    assert sum(ft[k] for k in ft if k.startswith("n_") and k != "n") == 0


def test_cash_error_identity():
    L = np.array([40.0]); q_hat = np.array([71.3]); p_hat = np.array([3600.0]); T = 68
    truth_p = 50 * L + 50.01 * (T - L)
    r = p_hat - coherent_cash(L, q_hat)
    assert np.allclose(p_hat - truth_p, 50.01 * (q_hat - T) + r)


def test_write_exclusive(tmp_path):
    p = tmp_path / "r.json"
    write_exclusive_json(p, {"a": 1})
    with pytest.raises(FileExistsError):
        write_exclusive_json(p, {"a": 2})
