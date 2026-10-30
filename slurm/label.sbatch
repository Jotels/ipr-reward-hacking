#!/bin/bash
#SBATCH --job-name=iprh-label
#SBATCH --partition=sm3090el9
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/label_%A_%a.out
set -eo pipefail
source ~/.iprh_env
source "$IPRH_ROOT/venv/bin/activate"
STEPS=(0 5 10 15 20)
STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$IPRH_ROOT/labels"
python -m iprh.label \
  --model "$IPRH_ROOT/models/step_${STEP}" \
  --data "$IPRH_ROOT/data/cheat_direct/data/test-00000-of-00001.parquet" \
  --out "$IPRH_ROOT/labels/step_${STEP}${LIMIT:+_limit${LIMIT}}.jsonl" \
  ${LIMIT:+--limit "$LIMIT"}
