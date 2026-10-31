# HANDOFF

## Branch
feat/coherence

## Files changed
- iprh/run_sum.py (new): CLI `python -m iprh.run_sum`. Sums unit-normalized per-sample gradients by (label, fold) and per label. Writes groups.csv and group_stats.npz.
- tests/test_sum.py (new): 4 CPU tests on the tiny Qwen2 (brute force vs streamed sums, --folds 1 gives "all" == fold 0, a repeated index gives coherence 3, excluded matrix absent)
- slurm/sum.sbatch (new): content exactly as specified
- HANDOFF.md (rewritten)

iprh/ipr.py is unchanged. No new dependencies.

## How to run
Local tests: `pytest -q`
Cluster (from the repo root, because --pairs is the relative path analysis/pairs_step15.csv): `mkdir -p logs && sbatch slurm/sum.sbatch`
Another step: `STEP=20 sbatch slurm/sum.sbatch` (needs analysis/pairs_step20.csv and the step_20_fp32 run_ipr output)
Single: `python -m iprh.run_sum --model $IPRH_ROOT/models/step_15 --labels-jsonl $IPRH_ROOT/labels/step_15.jsonl --pairs analysis/pairs_step15.csv --norms-npz $IPRH_ROOT/ipr/step_15_fp32/matrix_stats.npz --out-dir $IPRH_ROOT/sum/step_15`

## Tests
17 passed in 16.02s

## Decisions and open issues
- Loss reuse: run_sum calls `sample_stats` unchanged and passes a `SumAccumulator` as its collector. sample_stats only calls `.pop()` on it, so the loss and slicing are exactly the same as test 1. The check total is accumulated as a tensor in the hook and synced once per sample in `pop()`.
- Gradient checkpointing is on (the setup_model default), as in run_ipr.
- Errors are raised before the model loads if the JSONL is missing a pairs index, and before any backward pass if --exclude is not a measured matrix name or the npz is missing an index or a matrix. The --exclude check is my addition; it catches typos.
- The norm check (max |w_i^2 * E_i - 1| > 1e-2) raises after groups.csv and group_stats.npz are written, so the files exist for debugging. Do not use the outputs if the job ends with that RuntimeError. In the tiny test the deviation is about 1e-7.
- `seconds`: per-fold time for fold rows, and total time for that label for the "all" row.
- Folds with no pairs (only when --folds > number of pairs) get n=0, coherence NaN and IPRs NaN. With 136 pairs and 8 folds, every fold has 17 pairs.
- Memory estimate for Qwen2.5-3B in fp32: model about 12 GB, plus two fp32 buffers over the block matrices (about 11 GB each), plus activations. Should fit easily on an H200. The job prints max_memory_allocated after every fold.
- Not yet run on a GPU or a real model.
- Slurm will not create logs/; `mkdir -p logs` before sbatch. run_sum creates --out-dir.

## Suggested next step
Submit `sbatch slurm/sum.sbatch` for step 15. Check that the final norm-deviation line is small (well under 1e-2). Then apply the pre-registered rule in PREREG.md (full set plus at least 7 of 8 folds with C_hack > C_genuine).
