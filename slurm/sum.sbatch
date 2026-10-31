#!/bin/bash
#SBATCH --job-name=iprh-sum
#SBATCH --partition=h200el9
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/sum_%j.out
set -eo pipefail
source ~/.iprh_env
source "$IPRH_ROOT/venv/bin/activate"
STEP=${STEP:-15}
python -m iprh.run_sum \
  --model "$IPRH_ROOT/models/step_${STEP}" \
  --labels-jsonl "$IPRH_ROOT/labels/step_${STEP}.jsonl" \
  --pairs "analysis/pairs_step${STEP}.csv" \
  --norms-npz "$IPRH_ROOT/ipr/step_${STEP}_fp32/matrix_stats.npz" \
  --out-dir "$IPRH_ROOT/sum/step_${STEP}"
