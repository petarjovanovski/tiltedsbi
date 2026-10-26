#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

DATA_ROOT="${DATA_ROOT:-data/hh_inference_stability/hh_gNa_gK_T150_N200_rejectionavgP50_std_by_method_N100k_M10000}"
PILOT_DIR="${PILOT_DIR:-${DATA_ROOT}/calibration/em_h0p01_N100000}"
CALIBRATION_DIR="${CALIBRATION_DIR:-${PILOT_DIR}/diagonal_calibration}"
H_VALUES="${H_VALUES:-0.005 0.0025}"
SEED="${SEED:-1}"
PARTICLES="${PARTICLES:-10000}"
BANK_P="${BANK_P:-50}"
THREADS="${THREADS:-48}"
ROUNDS="${ROUNDS:-40}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-100}"
MIN_ACCEPTANCE="${MIN_ACCEPTANCE:-0.015}"

INITIAL_PRIOR_MIX="${INITIAL_PRIOR_MIX:-0.05}"
INITIAL_TOLERANCE="${INITIAL_TOLERANCE:-0.16}"
INITIAL_PROPOSAL_MAX_CENTERS="${INITIAL_PROPOSAL_MAX_CENTERS:-2000}"
SOURCE_CSV="${SOURCE_CSV:-${DATA_ROOT}/inference/em_h0p01_P50_M10000_seed6/round_22/particles.csv}"

[[ -f "${PILOT_DIR}/summary_metadata.json" ]] || {
  echo "Missing full-prior h=0.01 metadata: ${PILOT_DIR}/summary_metadata.json" >&2
  exit 1
}
[[ -f "${CALIBRATION_DIR}/summary.json" ]] || {
  echo "Missing full-prior h=0.01 calibration: ${CALIBRATION_DIR}/summary.json" >&2
  exit 1
}
[[ -f "$SOURCE_CSV" ]] || {
  echo "Missing corrected h=0.01 source cloud: $SOURCE_CSV" >&2
  exit 1
}

build_id=$(sbatch --parsable scripts/cluster/build_hh_bankavg_standardized.sh)
echo "submitted build: ${build_id}"

dependency="afterok:${build_id}"
source_csv="$SOURCE_CSV"
source_dir=""
initial_tolerance="$INITIAL_TOLERANCE"
for h in $H_VALUES; do
  h_tag="${h//./p}"
  case "$h" in
    0.005)  time_limit="04:00:00" ;;
    0.0025) time_limit="08:00:00" ;;
    *) echo "Unsupported reference timestep: ${h}" >&2; exit 1 ;;
  esac
  out_dir="${DATA_ROOT}/reference/em_h${h_tag}_cloudq0_P${BANK_P}_M${PARTICLES}_seed${SEED}"
  [[ ! -e "$out_dir" ]] || {
    echo "Refusing to overwrite ${out_dir}" >&2
    exit 1
  }
  job_id=$(sbatch --parsable \
    --dependency="$dependency" \
    --time="$time_limit" \
    --job-name="hh_ref_em_${h_tag}" \
    --export="ALL,DATA_ROOT=${DATA_ROOT},SOLVER=em,H=${h},SEED=${SEED},N_PRIOR=100000,PARTICLES=${PARTICLES},ROUNDS=${ROUNDS},BANK_P=${BANK_P},THREADS=${THREADS},PROPOSAL_CAP_FACTOR=${PROPOSAL_CAP_FACTOR},MIN_ACCEPTANCE=${MIN_ACCEPTANCE},PILOT_DIR=${PILOT_DIR},CALIBRATION_DIR=${CALIBRATION_DIR},OUT_DIR=${out_dir},INITIAL_TOLERANCE=${initial_tolerance},INITIAL_PARTICLES_CSV=${source_csv},INITIAL_PARTICLES_DIR=${source_dir},INITIAL_PRIOR_MIX=${INITIAL_PRIOR_MIX},INITIAL_PROPOSAL_MAX_CENTERS=${INITIAL_PROPOSAL_MAX_CENTERS}" \
    scripts/cluster/run_hh_rejection_bankavg_standardized.sh)
  echo "submitted EuM reference h=${h}: ${job_id} time=${time_limit}"
  dependency="afterok:${job_id}"
  source_csv=""
  source_dir="$out_dir"
  initial_tolerance=""
done
