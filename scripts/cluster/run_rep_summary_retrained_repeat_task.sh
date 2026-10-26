#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"

TASK_ID="${SLURM_ARRAY_TASK_ID:?This runner must be submitted as an array}"
SEED=$((43 + TASK_ID))
A_INFER="${A_INFER:?Set A_INFER}"
METHOD_INFER="${METHOD_INFER:?Set METHOD_INFER}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"
DATA_DIR="${DATA_DIR:-data/repressilator_inference_stability/repressilator_summary_retrain_full4_k20_x0_40_20_60_T100_obs2_sigma0_goldemAref10000Aprior10000_N1000000}"
OUT_DIR="${DATA_DIR}/posterior_bankavg_q25q50_M10000_P50_seed${SEED}/${METHOD_INFER}_A${A_INFER}"

export BUILD_DIR DATA_DIR OUT_DIR METHOD_INFER A_INFER SEED
export A_PRIOR=10000 A_REF=10000 METHOD_DATA=em N_PRIOR=1000000
export T=100 OBS_DT=2 BANK_P=50 BANK_THREADS=48
export PARTICLES=10000 ROUNDS=40 PROPOSAL_CAP_FACTOR=200
export EPS_Q=0.25 EPS_Q_AFTER_SWITCH=0.50
export EPS_Q_SWITCH_ACCEPTANCE=0.10 EPS_Q_SWITCH_MIN_ROUND=10

exec bash scripts/cluster/run_rep_direct_bank_abc_full4_A10000.sh
