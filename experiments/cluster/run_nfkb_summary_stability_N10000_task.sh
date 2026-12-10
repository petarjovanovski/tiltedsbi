#!/bin/bash
set -euo pipefail

A_VALUES=(10 16 20 25 32 40 50 64 80 100 125 160 200 250 400 500 800 1000 2000 5000 10000)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array task}"
if (( TASK_ID < 0 || TASK_ID >= ${#A_VALUES[@]} )); then
  echo "Invalid array task index: ${TASK_ID}" >&2
  exit 1
fi

A="${A_VALUES[$TASK_ID]}"
export SCENARIO=truth
export N_PATHS=10000
export A_LIST="$A"
export SKIP_REFERENCE=1
export OUT_FILE="truth_summaries_timed_A${A}.csv"

exec experiments/cluster/run_nfkb_summary_stability.sh
