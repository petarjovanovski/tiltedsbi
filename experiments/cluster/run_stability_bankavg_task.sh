#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"

MODEL="${MODEL:?MODEL must be lv, repressilator, or nfkb}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-${TASK_ID:-0}}"
SEED="${SEED:-42}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"

case "$MODEL" in
  lv)
    A_VALUES=(200 10 4 2)
    METHODS=(em stranglt ltlt kickdriftkick)
    n_methods=${#METHODS[@]}
    A_INFER=${A_VALUES[$((TASK_ID / n_methods))]}
    METHOD_INFER=${METHODS[$((TASK_ID % n_methods))]}
    DATA_DIR="data/lv_inference_stability/lv_final_obsdt2_T100_sigma0_goldemAref10000Aprior10000_N300000_P50_M10000"
    OUT_ROOT="${DATA_DIR}/bankavg_target_preserving_M10000_seed${SEED}"
    OUT_DIR="${OUT_ROOT}/abc_nn_${METHOD_INFER}_P50"
    export BUILD_DIR DATA_DIR OUT_DIR A_INFER METHOD_INFER SEED
    export A_PRIOR=10000 A_REF=10000 METHOD_DATA=em N_PRIOR=300000
    export T=100 OBS_DT=2 BANK_P=50 BANK_THREADS=48 PARTICLES=10000 ROUNDS=40
    bash experiments/cluster/run_lv_direct_bank_abc_obsdt5_A10000.sh
    ;;
  repressilator)
    A_VALUES=(200 100 40 20)
    METHODS=(em split)
    n_methods=${#METHODS[@]}
    A_INFER=${A_VALUES[$((TASK_ID / n_methods))]}
    METHOD_INFER=${METHODS[$((TASK_ID % n_methods))]}
    DATA_DIR="data/repressilator_inference_stability/repressilator_full4_k20_x0_40_20_60_T100_obs2_sigma0_goldemAref10000Aprior10000_N300000"
    OUT_ROOT="${DATA_DIR}/bankavg_target_preserving_M10000_seed${SEED}"
    OUT_DIR="${OUT_ROOT}/abc_direct_bank_${METHOD_INFER}_A${A_INFER}_P50_N10000_R20_seed${SEED}"
    export BUILD_DIR DATA_DIR OUT_DIR A_INFER METHOD_INFER SEED
    export A_PRIOR=10000 A_REF=10000 METHOD_DATA=em N_PRIOR=300000
    export T=100 OBS_DT=2 BANK_P=50 BANK_THREADS=48
    export PARTICLES=10000 ROUNDS=20
    bash experiments/cluster/run_rep_direct_bank_abc_full4_A10000.sh
    ;;
  nfkb)
    A_VALUES=(40 20 16 10)
    METHODS=(em kickdriftkick)
    n_methods=${#METHODS[@]}
    A_INFER=${A_VALUES[$((TASK_ID / n_methods))]}
    METHOD_INFER=${METHODS[$((TASK_ID % n_methods))]}
    DATA_DIR="data/nfkb_inference_stability/nfkb_final_full11_fixTNFKB_T200_nobs41_omega10000_sigma0_goldemAref10000Aprior10000_N300000_P50_M1000"
    OUT_ROOT="data/nfkb_inference_stability/nfkb_bankavg_target_preserving_T200_nobs41_omega10000_M10000_seed${SEED}"
    OUT_DIR="${OUT_ROOT}/abc_nn_${METHOD_INFER}_P50"
    OBS_CSV="${DATA_DIR}/nfkb_full11_observed_nobs41.csv"
    NN_MODEL="${DATA_DIR}/lightning/nfkb_regressor.pt"
    export BUILD_DIR DATA_DIR OUT_DIR OBS_CSV NN_MODEL A_INFER METHOD_INFER SEED
    export A_PRIOR=10000 A_REF=10000 METHOD_DATA=em N_PRIOR=300000
    export T=200 N_OBS=41 OMEGA=10000 BANK_P=50 BANK_THREADS=48
    export PARTICLES=10000 ROUNDS=40 EPS_Q=0.3 MIN_ACC=0.015
    bash experiments/cluster/run_nfkb_direct_bank_full11_A10000.sh
    ;;
  *)
    echo "Unknown MODEL=${MODEL}" >&2
    exit 2
    ;;
esac
