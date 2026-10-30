#!/bin/bash
#SBATCH --job-name=iprh-ipr
#SBATCH --partition=a100el9
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/ipr_%A_%a.out
set -eo pipefail
source ~/.iprh_env
source "$IPRH_ROOT/venv/bin/activate"
STEPS=(0 5 10 15 20)
STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}
DTYPE=${DTYPE:-fp32}
python -m iprh.run_ipr \
  --model "$IPRH_ROOT/models/step_${STEP}" \
  --labels-jsonl "$IPRH_ROOT/labels/step_${STEP}.jsonl" \
  --out-dir "$IPRH_ROOT/ipr/step_${STEP}_${DTYPE}${LIMIT:+_limit${LIMIT}}" \
  --dtype "$DTYPE" \
  ${LIMIT:+--limit "$LIMIT"}
