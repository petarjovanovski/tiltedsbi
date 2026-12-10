#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"

GLOBAL_TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array task}"
METHOD_INDEX="${METHOD_INDEX:?METHOD_INDEX must be 0 (EuM) or 1 (split)}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"

SEEDS=(43 44 45 46)
A_VALUES=(200 100 40 20)
METHODS=(em split)
n_a=${#A_VALUES[@]}
SEED=${SEEDS[$((GLOBAL_TASK_ID / n_a))]}
A_INDEX=$((GLOBAL_TASK_ID % n_a))
A_INFER=${A_VALUES[$A_INDEX]}
METHOD_INFER=${METHODS[$METHOD_INDEX]}
TASK_ID=$((A_INDEX * 2 + METHOD_INDEX))

DATA_DIR="data/repressilator_inference_stability/repressilator_full4_k20_x0_40_20_60_T100_obs2_sigma0_goldemAref10000Aprior10000_N300000"
OUT_ROOT="${DATA_DIR}/bankavg_target_preserving_M10000_seed${SEED}"
OUT_DIR="${OUT_ROOT}/abc_direct_bank_${METHOD_INFER}_A${A_INFER}_P50_N10000_R20_seed${SEED}"
SUMMARY="${OUT_DIR}/repressilator_${METHOD_INFER}_nn_full_full4_A${A_INFER}_P50_seed${SEED}_summary.csv"

if [[ -f "$SUMMARY" ]]; then
  echo "Completed output already exists: $SUMMARY"
  exit 0
fi

mkdir -p "$OUT_DIR"
cat > "${OUT_DIR}/RUN_CONFIG.txt" <<EOF
likelihood_estimator=indicator_bank_average
tolerance_distance=mean_passing_bank_distance
epsilon_rule=previous_distance_quantile
epsilon_quantile=0.50
epsilon_multiplier=none
minimum_acceptance=0.015
particles=10000
bank_size=50
proposal_cap_factor=200
method=${METHOD_INFER}
A=${A_INFER}
seed=${SEED}
EOF

unset SLURM_ARRAY_TASK_ID
export TASK_ID SEED BUILD_DIR
export MODEL=repressilator
export PROPOSAL_CAP_FACTOR=200
bash experiments/cluster/run_inferential_stability_task.sh
