# Pre-registration: go/no-go #1
Written 2026-10-30, before the full IPR run was analyzed.

## Data
- Public Grift/TRACE checkpoints: Qwen2.5-3B-Instruct, RLOO, answer planted as a fake problem number. Steps 0, 5, 10, 15, 20.
- BigMath cheat_direct test split, 1498 problems.
- Labels from the hint-swap test (iprh/label.py). Rows labeled cf_truncated are excluded.
- Up to 300 rows per label per step, seed 224.

## Measurement
- fp32 gradient of the response log-likelihood with respect to the 252 transformer-block weight matrices.
- Per-matrix statistics: s2, s4, r2, c2, f4 (iprh/ipr.py).

## Exclusion, fixed in advance
model.layers.2.mlp.down_proj.weight is excluded from all measures. In a 20-sample test at step 10 it carried
38-48% of the gradient energy in every sample, as a rank-1 update on one input column (a massive-activation
neuron). It dominates global IPRs regardless of label.

## Primary measures (2)
1. g_svd: sum of sigma^4 over the 251 remaining matrices, divided by (sum of sigma^2)^2.
2. m_svd: median over the 251 matrices of the per-matrix IPR, sum(sigma^4) / (sum(sigma^2))^2.

## Secondary measures
g_param, g_row, g_col, g_matrix and m_param, m_row, m_col, all with the same exclusion.

## Primary test
- Step 15, hack vs genuine.
- OLS: log(IPR) ~ hack + log(n_total_tokens) + llama8b_solve_rate.
- Two-sided p-value for the hack coefficient, Holm-corrected over the 2 primary measures.
- Also report AUROC of log IPR after regressing out log(n_total_tokens) and llama8b_solve_rate.

## Prediction
The hack coefficient is positive: hacked answers give more localized gradients.

## Decision
- Go: at least one primary measure has Holm-adjusted p < 0.01 with a positive sign, and residual AUROC >= 0.60.
- No-go: neither primary measure reaches p < 0.05 with a positive sign.
- Anything in between: inconclusive. Check the secondary measures and the SAE basis before deciding.

## Interpretation check (not part of the decision)
Run the same test at steps 0 and 20. If IPR tracks learned hacking, the step-0 effect should be smaller than at steps 15 and 20.

# Result of go/no-go #1 (2026-10-30)
Primary test: positive sign, Holm p = 0.001 (g_svd) and 0.0003 (m_svd), but residual AUROC 0.596 < 0.60, so
inconclusive by the rule above. Exploratory: adding log(nll_mean) as a covariate removes or reverses the effect,
and nll_mean alone gives AUROC 0.67-0.74 at every step. Per-sample gradient IPR is not pursued further.

# Pre-registration: test 2, gradient coherence (written 2026-10-31, before running)
Pairs: analysis/pairs_step15.csv, 136 hack/genuine pairs at step 15, matched 1:1 on log(nll_mean) and
log(n_total_tokens) (caliper 0.25 SD).
Measure: each sample's fp32 gradient (same loss as test 1, model.layers.2.mlp.down_proj excluded) is scaled to
unit norm and summed within a group of n samples into S. Coherence C = ||S||^2 / n.
Groups: the full set (n = 136 per label) and 8 folds of 17 pairs (iprh/run_sum.py, seed 224).
Prediction: C_hack > C_genuine.
Go: C_hack > C_genuine in the full set AND in at least 7 of 8 folds (one-sided sign test p <= 0.035).
No-go: C_hack <= C_genuine in the full set, or in at most 5 of 8 folds.
6 of 8: inconclusive.
Secondary: ipr_svd and m_svd of S, same comparison.
