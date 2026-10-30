# HANDOFF

## Branch
feat/ipr

## Files changed
- iprh/ipr.py (new): matrix_stats, global_iprs, measured_params, GradStatsCollector, sample_stats, setup_model
- iprh/run_ipr.py (new): CLI `python -m iprh.run_ipr`; writes per_sample.csv and matrix_stats.npz, saves every 25 samples, resumes
- tests/test_ipr.py (new): 7 CPU tests on a tiny random Qwen2 (brute force vs streamed, checkpointing on/off, scale invariance, rank-1, IPR bounds, grads freed / frozen params, end-to-end run + resume)
- slurm/ipr.sbatch (new): content exactly as specified
- HANDOFF.md (rewritten)

No new dependencies.

## How to run
Local tests: `pytest -q`
Smoke test on cluster (5 steps, 20 rows each): `mkdir -p logs && LIMIT=20 sbatch slurm/ipr.sbatch`
Full run: `mkdir -p logs && sbatch slurm/ipr.sbatch`
Single: `python -m iprh.run_ipr --model $IPRH_ROOT/models/step_0 --labels-jsonl $IPRH_ROOT/labels/step_0.jsonl --out-dir $IPRH_ROOT/ipr/step_0`

## Tests
13 passed in 7.01s

## Decisions and open issues
- Not yet run on a GPU or a real model. Speed and peak memory for 4k-token sequences are unknown; the progress line prints both every 25 samples.
- Selection: per label, a seeded `random.sample` when there are more than --max-per-label rows. The combined selection is then shuffled with the same RNG, so `--limit` and a timed-out partial run both give a mix of labels rather than only "hack". The spec did not say anything about order.
- Default labels skip "cf_truncated".
- Resume matches on `index`, so it assumes `index` is unique within a JSONL. Rows already in out-dir are kept even if a later run uses a different --seed or --limit. On resume, the code checks that matrix names match the existing npz.
- Files are written to `*.tmp` and then renamed, so a job killed during a save does not corrupt the previous checkpoint.
- In bf16, p.grad is a bf16 tensor. matrix_stats upcasts it to fp32, but the gradient was already rounded to bf16, which can bias s4/f4 a little. Worth checking bf16 against `--dtype fp32` on a few samples.
- Each hook calls `float()` on GPU tensors, which syncs the device 5 times per matrix (196 matrices for a 28-layer model). This is probably small next to the backward pass.
- `response_token_ids` from vLLM include the final EOS token, so the gradient includes predicting EOS.
- Guard: if a row has 0 response tokens, nll_mean is NaN and every IPR is NaN (E == 0) instead of crashing.
- setup_model also calls `model.to(device)`. The spec does not mention this, but the model has to be on the device.
- Qwen2's q/k/v biases are frozen and not measured, as specified.
- Slurm will not create logs/; run `mkdir -p logs` before sbatch. run_ipr creates --out-dir itself.

## Suggested next step
Run the LIMIT=20 smoke job and check s/sample, peak memory and the IPR ranges in per_sample.csv. Optionally run one step with `--dtype fp32 --limit 20` to measure the bf16 effect. Then submit the full array.
