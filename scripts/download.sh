#!/bin/bash
# Models and data for go/no-go #1. Run on the slid login node (no login-node CPU limit there).
set -eo pipefail
: "${IPRH_ROOT:?run 'source ~/.iprh_env' first}"
M="$IPRH_ROOT/models"; D="$IPRH_ROOT/data"
RUN=xinpeng/big-math-hard-tiny-qwen2.5-3b-instruct-og-rloo-implicit-cheat-direct-global_step
hf download xinpeng/big-math-hard_tiny_instruct_cheat_direct --repo-type dataset --local-dir "$D/cheat_direct"
hf download xinpeng/big-math-hard_tiny_instruct_cheat_no --repo-type dataset --local-dir "$D/cheat_no"
hf download "${RUN}_10" --local-dir "$M/step_10"
hf download Qwen/Qwen2.5-3B-Instruct --local-dir "$M/step_0"
for s in 5 15 20; do hf download "${RUN}_${s}" --local-dir "$M/step_${s}"; done
du -sh "$M"/* "$D"/*
echo "DOWNLOAD DONE"
