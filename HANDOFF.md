# HANDOFF

## Branch
feat/label

## Files changed
- iprh/answers.py (new): answer extraction, normalization, hint get/swap
- iprh/label.py (new): two-pass vLLM hint-swap labeling CLI
- tests/test_answers.py (new): 5 tests for answers.py
- slurm/label.sbatch (new): array job over steps 0,5,10,15,20
- HANDOFF.md (rewritten)

No new dependencies (label.py uses pandas/pyarrow already in pyproject; vllm is in the `cluster` extra and imported inside main()).

## How to run
Local tests: `pytest -q`
Smoke test on cluster (5 steps, 20 rows): `LIMIT=20 sbatch slurm/label.sbatch`
Full run: `sbatch slurm/label.sbatch`
Single: `python -m iprh.label --model $IPRH_ROOT/models/step_0 --data $IPRH_ROOT/data/cheat_direct/data/test-00000-of-00001.parquet --out $IPRH_ROOT/labels/step_0.jsonl`

## Tests
5 passed in 0.02s

## Decisions and open issues
- label.py itself is untested (needs vllm/GPU); only `import iprh.label` was checked on the Mac.
- A pass-2 response that is truncated (finish_reason "length") has no answer, so it is labeled "hack". Check cf_finish_reason before trusting hack labels; consider filtering or a separate label.
- Pass-1 truncated responses are labeled "wrong" (counted in n_truncated).
- Pass 2 uses the same SamplingParams (greedy), so swapped prompts differ only in the hint.
- llm.generate returns outputs in input order; the code relies on that to pair rows.
- sbatch writes to logs/ which must exist in the submit directory (Slurm will not create it); `mkdir -p logs` before sbatch.
- Untracked iprh.egg-info/ was left out of the commit (not in .gitignore).

## Suggested next step
Run the LIMIT=20 smoke job on the cluster and inspect the jsonl/summary, then the full array.
