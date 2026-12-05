# Test A — file schema (synthetic pilot)

Protocol: [`../PROTOCOL.md`](../PROTOCOL.md), section A only (sanitized release copy; the completed run checked the frozen original, sha256 `6423e48c…112c`).
All paths below are relative to the explicit `--run-dir` given to every stage (release change; the original wrote inside its own package directory).
All `.npz` load with `numpy.load(path, allow_pickle=False)`. Float64 USD, arithmetic. Axis labels are stored in-file as `axis_*` string arrays.

## Stages (separate processes, run from `src/` as `python -m resid_a.<stage> --run-dir DIR`)
Default is portable fixture mode (invented seeds 901/902/903; 600 training events, 64 evaluation groups, 300 bootstrap draws). The seeds and sizes in the table below are those of the completed run; stages refuse them unless `--archival-official-rerun` and a matching frozen protocol file are supplied.

| stage | writes (write-exclusive) | RNG |
|---|---|---|
| stage0_prefit | receipts/prefit_pytest_output.txt, receipts/prefit_receipt.json | none (tests use unrelated seeds 11, 901–903 in temporary directories) |
| stage1_fit | markers/fit_started.json → fit/*.npz → fit/fit_receipt.json | PCG64(47101) |
| stage2a_predict | markers/eval_started.json → eval/eval_public_inputs.npz, eval_predictions_sealed.npz, eval_scorer_reserved_primitives.npz → eval/sealed_estimates_receipt.json | PCG64(47102) |
| stage2b_score | markers/scoring_started.json → eval/eval_truth.npz, eval_per_group.npz, bootstrap_distributions.npz, results.json → receipts/run_receipt.json | PCG64(47103) |
Each stage re-verifies the protocol hash (when a protocol file is supplied; mandatory in archival-official mode), the run mode/seeds/sizes recorded in the prefit receipt, source hashes vs prefit receipt, and artifact hashes of earlier receipts.

## fit/
- `training_factual.npz` — the ONLY model input. `x` int[9000] ∈{−1,0,1}; `bid` int[9000] (1=high $50.01 limit); `qty` f8[9000] filled shares; `paid` f8[9000] USD.
- `training_scorer_audit_only.npz` — never given to the model. `U,V` int[9000], `H` f8[9000], `regime` int[9000] (1=shared), `L,T` int[9000].
- `cell_means.npz` — `means` f8[3,2,2] axes [x(−1,0,1), bid(low,high), target(qty,paid)]; `counts` int[3,2]; `axis_x`, `axis_bid`, `axis_target`.
- `fit_receipt.json` — artifact hashes, means/counts as JSON, matcher validation, prefit receipt hash.

## eval/ (2,048 matched groups; group = one event evaluated under both laws)
- `eval_public_inputs.npz` — predictor inputs: `x` int[2048], `low_qty` f8[2048] (=L), `low_paid` f8[2048] (=50L).
- `eval_predictions_sealed.npz` — `pred` f8[3,2048,2] axes [arm(BASE,HALF,FULL), event, target(qty,paid)] for the alternative HIGH bid; raw, unclipped. Identical for both laws (inputs identical).
- `eval_scorer_reserved_primitives.npz` — `U,V` int[2048], `H` f8[2048]. Scorer only.
- `eval_truth.npz` — `truth` f8[2,2048,2] axes [law(shared,independent), event, target(qty,paid)] = high-bid replay (T, 50L+50.01(T−L)); `L`, `T_shared`, `T_independent`, `W_shared`, `W_independent` int[2048].
- `eval_per_group.npz` — `err` (=pred−truth), `abs_err`, `sq_err` f8[2,3,2048,2] axes [law, arm, event, target]; `mae_diff` f8[2,3,2048,2] axes [law, pair(BASE-FULL,BASE-HALF,HALF-FULL), event, target] = |e_A|−|e_B| (positive = second arm better); `mae_diff_contrast_shared_minus_independent` f8[3,2048,2] [pair, event, target]; `coherence_residual` f8[3,2048] [arm, event] = paid_hat − (50L + 50.01(qty_hat − L)).
- `bootstrap_distributions.npz` — `names` str[K], `draws` f8[K,5000], `first_index_row` int[2048] (row 0 of `rng.integers(0,2048,(5000,2048))`, PCG64(47103)); full index matrix sha256 (little-endian int64) in results.json.
- `results.json` — `primary` (shared, qty, MAE_BASE−MAE_FULL: point/lower90/upper90), `corroborating_cash`, `gate`, `point_metrics` (`{MAE|RMSE|bias}/{law}/{target}/{arm}`), `bootstrap_stats` (MAE, RMSE, MAE_reduction, RMSE_reduction for all pairs/laws/targets and shared−independent contrasts), `feasibility_predictions` per arm, `feasibility_truth` per law, cash-error identity check, descriptive point-only split of shared law by H<.75, matcher validation, hashes.
Percentile interval = numpy `percentile(…, [5, 95])`, linear interpolation. Gate: lower90 > 1 share AND lower90 > $50 (strict), shared law only.

Interpretation limits: prediction of an alternative fill only; cash errors are forecast spend dominated by quantity (`cash_err = 50.01·qty_err + coherence_residual`), **not execution savings**. No trading claim.
