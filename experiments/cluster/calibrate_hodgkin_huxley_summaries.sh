#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -J hh_cal
#SBATCH -o logs/hh_cal_%j.out
#SBATCH -e logs/hh_cal_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

DATA_ROOT="${DATA_ROOT:-data/hh_inference_stability/hh_gNa_gK_T150_N200_rejectionavgP50_std_by_method_N100k_M10000}"
OBS_CSV="${OBS_CSV:-${DATA_ROOT}/observed/hh_observed_em_T150_h1e-4_N200_seed42.csv}"
SOLVER="${SOLVER:-em}"
H="${H:-0.01}"
N_PRIOR="${N_PRIOR:-100000}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
T="${T:-150}"
PILOT_SEED="${PILOT_SEED:-20260730}"

H_TAG="${H//./p}"
PILOT_DIR="${PILOT_DIR:-${DATA_ROOT}/calibration/${SOLVER}_h${H_TAG}_N${N_PRIOR}}"
CALIBRATION_DIR="${CALIBRATION_DIR:-${PILOT_DIR}/diagonal_calibration}"
THETA_BIN="${PILOT_DIR}/prior_theta_N${N_PRIOR}_P2.bin"
SUMMARY_BIN="${PILOT_DIR}/prior_summary_N${N_PRIOR}_S7.bin"

[[ -f "$OBS_CSV" ]] || { echo "Missing observed CSV: $OBS_CSV" >&2; exit 1; }
mkdir -p "$PILOT_DIR" "$CALIBRATION_DIR"

if [[ ! -f "$THETA_BIN" || ! -f "$SUMMARY_BIN" || ! -f "${PILOT_DIR}/summary_metadata.json" ]]; then
  ./build/hh_prepare_summary_data \
    --solver "$SOLVER" --dt "$H" --T "$T" \
    --N_prior "$N_PRIOR" --seed "$PILOT_SEED" --threads "$THREADS" \
    --observed_csv "$OBS_CSV" --out_dir "$PILOT_DIR" \
    --gL 0.3 \
    --prior_gNa_lo 0.5 --prior_gNa_hi 80 \
    --prior_gK_lo 0.0001 --prior_gK_hi 15 \
    --Nm 200 --Nh 200 --Nn 200 \
    --spike_threshold 0 --rest_threshold -50
else
  echo "Reusing PPS: ${PILOT_DIR}"
fi

if [[ ! -f "${CALIBRATION_DIR}/summary.json" ]]; then
  ./build/hh_fit_whitening \
    --data-dir "$PILOT_DIR" \
    --out-dir "$CALIBRATION_DIR" \
    --h-quantile 0.5 --diagonal
else
  echo "Reusing calibration: ${CALIBRATION_DIR}"
fi

echo "solver=${SOLVER}"
echo "numerical_h=${H}"
echo "pilot_dir=${PILOT_DIR}"
echo "calibration_dir=${CALIBRATION_DIR}"
