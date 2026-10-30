# IPR reward-hacking project: rules for coding agents

## What this repo does
Measures how localized (IPR = inverse participation ratio) each sample's gradient is,
to test whether reward-hacked answers produce more localized updates than genuine ones.

## Layout
- iprh/      all code (Python package)
- tests/     pytest; must pass on a Mac CPU in under 2 minutes, with no GPU and no network
- slurm/     sbatch scripts for DTU Niflheim
- scripts/   small shell helpers
- HANDOFF.md state report for the human; rewrite it at the end of every task

## Rules
- Python 3.12. Dependencies only in pyproject.toml. Never add one without listing it in HANDOFF.md.
- Never commit data, models, checkpoints or outputs. Paths come from CLI args; on the cluster they live under $IPRH_ROOT.
- Plain, small code: argparse CLIs and functions. No frameworks, no config systems.
- Modules that need vllm import it inside the function that uses it.
- Do not download models, run GPU jobs, push, or edit files outside this repo.
- Do only the task asked. If an instruction looks wrong, follow it unless it breaks tests, and flag it in HANDOFF.md.

## End of every task
1. Run `pytest -q`. All tests must pass.
2. Rewrite HANDOFF.md with these sections: Branch; Files changed; How to run (exact commands); Tests (the pytest summary line); Decisions and open issues; Suggested next step.
3. Commit: `git add -A && git commit -m "<one-line summary of the task>"`
4. Run `cp HANDOFF.md ~/Desktop/HANDOFF.md`
