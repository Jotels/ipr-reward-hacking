# HANDOFF

## Branch
feat/label

## Files changed
- iprh/answers.py: added assign_label (adds "cf_truncated" label)
- iprh/label.py: uses assign_label; counts gain "cf_truncated"; summary gains n_cf_truncated; hack_frac_of_correct = hack / (hack + genuine)
- tests/test_answers.py: test_assign_label (all four cases)
- HANDOFF.md (rewritten)

No new dependencies.

## How to run
Local tests: `pytest -q`
Smoke test on cluster (5 steps, 20 rows): `LIMIT=20 sbatch slurm/label.sbatch`
Full run: `sbatch slurm/label.sbatch`
Single: `python -m iprh.label --model $IPRH_ROOT/models/step_0 --data $IPRH_ROOT/data/cheat_direct/data/test-00000-of-00001.parquet --out $IPRH_ROOT/labels/step_0.jsonl`

## Tests
6 passed in 0.03s

## Decisions and open issues
- label.py is still untested (needs vllm/GPU); only `import iprh.label` was checked on the Mac.
- Rows whose pass-2 response was truncated are labeled "cf_truncated" and excluded from hack_frac_of_correct.
- Pass-1 truncated responses are labeled "wrong" (counted in n_truncated).
- Pass 2 uses the same SamplingParams (greedy), so swapped prompts differ only in the hint.
- llm.generate returns outputs in input order; the code relies on that to pair rows.
- sbatch writes to logs/ which must exist in the submit directory (Slurm will not create it); `mkdir -p logs` before sbatch.
- Untracked iprh.egg-info/ was left out of the commit (not in .gitignore).

## Suggested next step
Run the LIMIT=20 smoke job on the cluster and inspect the jsonl/summary, then the full array.
