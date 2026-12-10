#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

DATA_ROOT="${DATA_ROOT:-data/hh_inference_stability/hh_gNa_gK_T150_N200_rejectionavgP50_std_by_method_N100k_M10000}"
OBS_CSV="${OBS_CSV:-${DATA_ROOT}/observed/hh_observed_em_T150_h1e-4_N200_seed42.csv}"
SOLVERS="${SOLVERS:-em ls lt milstein}"
H_VALUES="${H_VALUES:-0.01 0.02 0.05 0.075 0.1}"
SEEDS="${SEEDS:-1 2 3 4 5}"
N_PRIOR="${N_PRIOR:-100000}"
PARTICLES="${PARTICLES:-10000}"
ROUNDS="${ROUNDS:-40}"
BANK_P="${BANK_P:-50}"
THREADS="${THREADS:-48}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-100}"
MIN_ACCEPTANCE="${MIN_ACCEPTANCE:-0.015}"
CALIBRATION_TIME="${CALIBRATION_TIME:-}"
INFERENCE_TIME="${INFERENCE_TIME:-}"

mkdir -p "$(dirname "$OBS_CSV")"

build_id=$(sbatch --parsable experiments/cluster/build_hodgkin_huxley_inference.sh)
observed_id=$(sbatch --parsable \
  --dependency="afterok:${build_id}" \
  --export="ALL,OBS_CSV=${OBS_CSV},T=150,H_REF=0.0001,OBS_SEED=42,NM=200,NH=200,NN=200" \
  experiments/cluster/prepare_hodgkin_huxley_observations.sh)

echo "submitted build: ${build_id}"
echo "submitted observed path: ${observed_id}"

for solver in $SOLVERS; do
  for h in $H_VALUES; do
    h_tag="${h//./p}"
    case "$h" in
      0.01) calibration_time="${CALIBRATION_TIME:-00:30:00}"; inference_time="${INFERENCE_TIME:-06:00:00}" ;;
      0.02) calibration_time="${CALIBRATION_TIME:-00:25:00}"; inference_time="${INFERENCE_TIME:-02:00:00}" ;;
      0.05) calibration_time="${CALIBRATION_TIME:-00:20:00}"; inference_time="${INFERENCE_TIME:-01:15:00}" ;;
      0.1)  calibration_time="${CALIBRATION_TIME:-00:20:00}"; inference_time="${INFERENCE_TIME:-01:00:00}" ;;
      *)    calibration_time="${CALIBRATION_TIME:-00:30:00}"; inference_time="${INFERENCE_TIME:-03:00:00}" ;;
    esac
    pilot_dir="${DATA_ROOT}/calibration/${solver}_h${h_tag}_N${N_PRIOR}"
    calibration_dir="${pilot_dir}/diagonal_calibration"
    calibration_id=$(sbatch --parsable \
      --dependency="afterok:${observed_id}" \
      --time="$calibration_time" \
      --job-name="hh_cal_${solver}_${h_tag}" \
      --export="ALL,DATA_ROOT=${DATA_ROOT},OBS_CSV=${OBS_CSV},SOLVER=${solver},H=${h},N_PRIOR=${N_PRIOR},THREADS=${THREADS},PILOT_DIR=${pilot_dir},CALIBRATION_DIR=${calibration_dir}" \
      experiments/cluster/calibrate_hodgkin_huxley_summaries.sh)
    echo "submitted calibration solver=${solver} h=${h}: ${calibration_id}"

    for seed in $SEEDS; do
      out_dir="${DATA_ROOT}/inference/${solver}_h${h_tag}_P${BANK_P}_M${PARTICLES}_seed${seed}"
      inference_id=$(sbatch --parsable \
        --dependency="afterok:${calibration_id}" \
        --time="$inference_time" \
        --job-name="hh_rej_${solver}_${h_tag}_s${seed}" \
        --export="ALL,DATA_ROOT=${DATA_ROOT},SOLVER=${solver},H=${h},SEED=${seed},N_PRIOR=${N_PRIOR},PARTICLES=${PARTICLES},ROUNDS=${ROUNDS},BANK_P=${BANK_P},THREADS=${THREADS},PROPOSAL_CAP_FACTOR=${PROPOSAL_CAP_FACTOR},MIN_ACCEPTANCE=${MIN_ACCEPTANCE},PILOT_DIR=${pilot_dir},CALIBRATION_DIR=${calibration_dir},OUT_DIR=${out_dir}" \
        experiments/cluster/run_hodgkin_huxley_inference.sh)
      echo "submitted inference solver=${solver} h=${h} seed=${seed} time=${inference_time}: ${inference_id}"
    done
  done
done
