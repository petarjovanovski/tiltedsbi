#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH -J hh_rejavg
#SBATCH -o logs/hh_rejavg_%j.out
#SBATCH -e logs/hh_rejavg_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

DATA_ROOT="${DATA_ROOT:-data/hh_inference_stability/hh_gNa_gK_T150_N200_rejectionavgP50_std_by_method_N100k_M10000}"
BUILD_DIR="${BUILD_DIR:-build}"
SOLVER="${SOLVER:-em}"
H="${H:-0.01}"
SEED="${SEED:-1}"
N_PRIOR="${N_PRIOR:-100000}"
PARTICLES="${PARTICLES:-10000}"
ROUNDS="${ROUNDS:-40}"
BANK_P="${BANK_P:-50}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-100}"
MIN_ACCEPTANCE="${MIN_ACCEPTANCE:-0.015}"
INITIAL_TOLERANCE="${INITIAL_TOLERANCE:-}"

H_TAG="${H//./p}"
PILOT_DIR="${PILOT_DIR:-${DATA_ROOT}/calibration/${SOLVER}_h${H_TAG}_N${N_PRIOR}}"
CALIBRATION_DIR="${CALIBRATION_DIR:-${PILOT_DIR}/diagonal_calibration}"
OUT_DIR="${OUT_DIR:-${DATA_ROOT}/inference/${SOLVER}_h${H_TAG}_P${BANK_P}_M${PARTICLES}_seed${SEED}}"

[[ -f "${PILOT_DIR}/summary_metadata.json" ]] || {
  echo "Missing method-specific metadata: ${PILOT_DIR}/summary_metadata.json" >&2
  exit 1
}
[[ -f "${CALIBRATION_DIR}/summary.json" ]] || {
  echo "Missing method-specific calibration: ${CALIBRATION_DIR}/summary.json" >&2
  exit 1
}

INITIAL_ARGS=()
if [[ -n "$INITIAL_TOLERANCE" ]]; then
  INITIAL_ARGS+=(--initial-tolerance "$INITIAL_TOLERANCE")
fi

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 \
"./${BUILD_DIR}/hh_guided_abc_smc" \
  --data-dir "$PILOT_DIR" \
  --calibration "$CALIBRATION_DIR" \
  --solver "$SOLVER" --dt "$H" \
  --rounds "$ROUNDS" --particles "$PARTICLES" --P "$BANK_P" \
  --proposal-cap-factor "$PROPOSAL_CAP_FACTOR" \
  --min-acceptance "$MIN_ACCEPTANCE" \
  "${INITIAL_ARGS[@]}" \
  --seed "$SEED" --threads "$THREADS" \
  --out-dir "$OUT_DIR"

echo "out_dir=${OUT_DIR}"
echo "solver=${SOLVER} numerical_h=${H}"
echo "round_limit=${ROUNDS} bank_size=${BANK_P}"
echo "proposal_cap_factor=${PROPOSAL_CAP_FACTOR} min_acceptance=${MIN_ACCEPTANCE}"
echo "initial_tolerance=${INITIAL_TOLERANCE}"
echo "likelihood_estimator=indicator_bank_average"
