#!/bin/bash
#SBATCH --job-name=iprh-ipr
#SBATCH --partition=sm3090el9
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/ipr_%A_%a.out
set -eo pipefail
source ~/.iprh_env
source "$IPRH_ROOT/venv/bin/activate"
STEPS=(0 5 10 15 20)
STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}
python -m iprh.run_ipr \
  --model "$IPRH_ROOT/models/step_${STEP}" \
  --labels-jsonl "$IPRH_ROOT/labels/step_${STEP}.jsonl" \
  --out-dir "$IPRH_ROOT/ipr/step_${STEP}${LIMIT:+_limit${LIMIT}}" \
  ${LIMIT:+--limit "$LIMIT"}
