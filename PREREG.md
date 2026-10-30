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
