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
source "$PROJECT/scripts/cluster/casr_env.sh"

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
EVAL_BATCH="${EVAL_BATCH:-250}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-100}"
MIN_ACCEPTANCE="${MIN_ACCEPTANCE:-0.015}"
INITIAL_TOLERANCE="${INITIAL_TOLERANCE:-}"
INITIAL_GNA_LO="${INITIAL_GNA_LO:-}"
INITIAL_GNA_HI="${INITIAL_GNA_HI:-}"
INITIAL_GK_LO="${INITIAL_GK_LO:-}"
INITIAL_GK_HI="${INITIAL_GK_HI:-}"
INITIAL_PRIOR_MIX="${INITIAL_PRIOR_MIX:-0.05}"
INITIAL_PARTICLES_CSV="${INITIAL_PARTICLES_CSV:-}"
INITIAL_PARTICLES_DIR="${INITIAL_PARTICLES_DIR:-}"
INITIAL_PROPOSAL_MAX_CENTERS="${INITIAL_PROPOSAL_MAX_CENTERS:-2000}"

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
if [[ -z "$INITIAL_PARTICLES_CSV" && -n "$INITIAL_PARTICLES_DIR" ]]; then
  INITIAL_PARTICLES_CSV="$(find "$INITIAL_PARTICLES_DIR" -type f -path '*/round_*/particles.csv' | sort -V | tail -1)"
fi
if [[ -z "$INITIAL_TOLERANCE" && -n "$INITIAL_PARTICLES_DIR" &&
      -f "$INITIAL_PARTICLES_DIR/round_summary.csv" ]]; then
  INITIAL_TOLERANCE="$(tail -1 "$INITIAL_PARTICLES_DIR/round_summary.csv" | cut -d, -f4)"
fi
if [[ -n "$INITIAL_PARTICLES_CSV" ]]; then
  [[ -f "$INITIAL_PARTICLES_CSV" ]] || {
    echo "Missing initial particle cloud: $INITIAL_PARTICLES_CSV" >&2
    exit 1
  }
  INITIAL_ARGS+=(
    --initial-particles-csv "$INITIAL_PARTICLES_CSV"
    --initial-proposal-prior-mix "$INITIAL_PRIOR_MIX"
    --initial-proposal-max-centers "$INITIAL_PROPOSAL_MAX_CENTERS"
  )
elif [[ -n "$INITIAL_GNA_LO" || -n "$INITIAL_GNA_HI" ||
      -n "$INITIAL_GK_LO" || -n "$INITIAL_GK_HI" ]]; then
  [[ -n "$INITIAL_GNA_LO" && -n "$INITIAL_GNA_HI" &&
     -n "$INITIAL_GK_LO" && -n "$INITIAL_GK_HI" ]] || {
    echo "All informed initial-proposal bounds must be set" >&2
    exit 1
  }
  INITIAL_ARGS+=(
    --initial-proposal-gNa-lo "$INITIAL_GNA_LO"
    --initial-proposal-gNa-hi "$INITIAL_GNA_HI"
    --initial-proposal-gK-lo "$INITIAL_GK_LO"
    --initial-proposal-gK-hi "$INITIAL_GK_HI"
    --initial-proposal-prior-mix "$INITIAL_PRIOR_MIX"
  )
fi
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
  --seed "$SEED" --threads "$THREADS" --eval-batch "$EVAL_BATCH" \
  --out-dir "$OUT_DIR"

echo "out_dir=${OUT_DIR}"
echo "solver=${SOLVER} numerical_h=${H}"
echo "round_limit=${ROUNDS} bank_size=${BANK_P}"
echo "proposal_cap_factor=${PROPOSAL_CAP_FACTOR} min_acceptance=${MIN_ACCEPTANCE}"
echo "initial_particles_csv=${INITIAL_PARTICLES_CSV}"
echo "initial_tolerance=${INITIAL_TOLERANCE}"
echo "likelihood_estimator=indicator_bank_average"
