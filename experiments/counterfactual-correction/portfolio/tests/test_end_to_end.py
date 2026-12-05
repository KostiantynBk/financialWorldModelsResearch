"""Tiny unrelated end-to-end fixture (non-official seeds, few episodes)."""
import numpy as np

from tb import config as K
from tb.generate import fit_or_cal_market, eval_markets
from tb.model import fit_ridge, fit_rows, base_forecasts, fit_beta
from tb.score import bootstrap_index
from tb.stage2_eval import simulate_branch, TRACE_KEYS
from tb.stage3_score import verify_branch


def test_tiny_pipeline():
    _, _, mf = fit_or_cal_market(101, 6, 3)
    X, y = fit_rows(mf["O"], mf["C"])
    params = fit_ridge(X, y)
    _, _, mc = fit_or_cal_market(102, 4, 2)
    beta = fit_beta(base_forecasts(params, mc["O"], mc["C"]), mc["O"], mc["C"])["beta"]
    assert np.isfinite(beta)
    _, mk = eval_markets(103, 2)
    for br in K.BRANCHES:
        mu, e, fc, tr = simulate_branch(mk[br]["O"], mk[br]["C"], params, beta)
        assert set(tr) == set(K.ALL_ACCOUNTS)
        assert tr["OFF"]["target"].shape == (2, 64, 5)
        # identical day-8 first decision book (all cash) for all arms
        assert np.all(tr["ON"]["w0"][:, 0] == 0) and np.all(tr["OFF"]["w0"][:, 0] == 0)
        d = {"O": mk[br]["O"], "C": mk[br]["C"], "fc": fc, "tr": tr}
        checks = verify_branch(d)
        assert checks["target_recompute"] == 0.0
