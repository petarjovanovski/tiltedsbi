#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 5:00:00
#SBATCH -J nfkb_bank
#SBATCH -o logs/nfkb_bank_%j.out
#SBATCH -e logs/nfkb_bank_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-}"
CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/scripts/cluster/casr_env.sh"

TORCH_LIB=$(python -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')")
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
METHOD_INFER="${METHOD_INFER:-em}"
A_INFER="${A_INFER:-${A_PRIOR}}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-200}"
N_OBS="${N_OBS:-41}"
OMEGA="${OMEGA:-10000}"
SEED="${SEED:-42}"
BANK_P="${BANK_P:-50}"
BANK_THREADS="${BANK_THREADS:-${THREADS:-${SLURM_CPUS_PER_TASK:-48}}}"
ROUNDS="${ROUNDS:-40}"
PARTICLES="${PARTICLES:-1000}"
EPS_Q="${EPS_Q:-0.5}"
EPS_Q_AFTER_SWITCH="${EPS_Q_AFTER_SWITCH:-}"
EPS_Q_SWITCH_ACCEPTANCE="${EPS_Q_SWITCH_ACCEPTANCE:-}"
EPS_Q_SWITCH_MIN_ROUND="${EPS_Q_SWITCH_MIN_ROUND:-}"
MIN_ACC="${MIN_ACC:-0.015}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-100}"
INITIAL_PARTICLES_CSV="${INITIAL_PARTICLES_CSV:-}"
INITIAL_PARTICLES_DIR="${INITIAL_PARTICLES_DIR:-}"
INITIAL_EPSILON="${INITIAL_EPSILON:-}"
INITIAL_PRIOR_MIX="${INITIAL_PRIOR_MIX:-0.05}"
INITIAL_PROPOSAL_MAX_CENTERS="${INITIAL_PROPOSAL_MAX_CENTERS:-2000}"
INITIAL_BOX_LO="${INITIAL_BOX_LO:-}"
INITIAL_BOX_HI="${INITIAL_BOX_HI:-}"
DATA_DIR="${DATA_DIR:-data/nfkb_inference_stability/nfkb_full11_T200_nobs41_omega10000_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"
BUILD_DIR="${BUILD_DIR:-build_torch}"

OBS_CSV="${OBS_CSV:-${DATA_DIR}/nfkb_full11_observed_nobs${N_OBS}.csv}"
NN_MODEL="${NN_MODEL:-${DATA_DIR}/lightning/nfkb_regressor.pt}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/abc_nn_${METHOD_INFER}_A${A_INFER}_P${BANK_P}}"

if [[ ! -f "$OBS_CSV" ]]; then
  echo "Missing observed CSV: $OBS_CSV" >&2
  exit 1
fi
if [[ ! -f "$NN_MODEL" ]]; then
  echo "Missing NN model: $NN_MODEL" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

extra_args=()
if [[ -n "$EPS_Q_AFTER_SWITCH" || -n "$EPS_Q_SWITCH_ACCEPTANCE" ||
      -n "$EPS_Q_SWITCH_MIN_ROUND" ]]; then
  [[ -n "$EPS_Q_AFTER_SWITCH" && -n "$EPS_Q_SWITCH_ACCEPTANCE" &&
     -n "$EPS_Q_SWITCH_MIN_ROUND" ]] || {
    echo "All adaptive epsilon-quantile settings must be provided together" >&2
    exit 1
  }
  extra_args+=(
    --eps_quantile_after_switch "$EPS_Q_AFTER_SWITCH"
    --eps_quantile_switch_acceptance "$EPS_Q_SWITCH_ACCEPTANCE"
    --eps_quantile_switch_min_round "$EPS_Q_SWITCH_MIN_ROUND"
  )
fi
if [[ -z "$INITIAL_PARTICLES_CSV" && -n "$INITIAL_PARTICLES_DIR" ]]; then
  INITIAL_PARTICLES_CSV="$(find "$INITIAL_PARTICLES_DIR" -type f -name 'round_*_particles.csv' | sort -V | tail -1)"
fi
if [[ -z "$INITIAL_EPSILON" && -n "$INITIAL_PARTICLES_DIR" ]]; then
  source_rounds_csv="$(find "$INITIAL_PARTICLES_DIR" -type f -name '*_rounds.csv' | sort -V | tail -1)"
  if [[ -n "$source_rounds_csv" ]]; then
    INITIAL_EPSILON="$(tail -1 "$source_rounds_csv" | cut -d, -f2)"
  fi
fi
if [[ -n "$INITIAL_PARTICLES_CSV" ]]; then
  [[ -f "$INITIAL_PARTICLES_CSV" ]] || {
    echo "Missing initial particle cloud: $INITIAL_PARTICLES_CSV" >&2
    exit 1
  }
  [[ -n "$INITIAL_EPSILON" ]] || {
    echo "INITIAL_EPSILON is required with an initial particle cloud" >&2
    exit 1
  }
  extra_args+=(
    --initial_particles_csv "$INITIAL_PARTICLES_CSV"
    --initial_epsilon "$INITIAL_EPSILON"
    --initial_proposal_prior_mix "$INITIAL_PRIOR_MIX"
    --initial_proposal_max_centers "$INITIAL_PROPOSAL_MAX_CENTERS"
  )
fi
if [[ -n "$INITIAL_BOX_LO" || -n "$INITIAL_BOX_HI" ]]; then
  [[ -z "$INITIAL_PARTICLES_CSV" ]] || {
    echo "Choose either initial particles or an initial box" >&2
    exit 1
  }
  [[ -n "$INITIAL_BOX_LO" && -n "$INITIAL_BOX_HI" ]] || {
    echo "INITIAL_BOX_LO and INITIAL_BOX_HI must be set together" >&2
    exit 1
  }
  extra_args+=(--initial_box_lo "$INITIAL_BOX_LO" --initial_box_hi "$INITIAL_BOX_HI")
  if [[ -n "$INITIAL_EPSILON" ]]; then
    extra_args+=(--initial_epsilon "$INITIAL_EPSILON")
  fi
fi

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
"./${BUILD_DIR}/nfkb_abc_experiment" \
  --method "$METHOD_INFER" \
  --A "$A_INFER" \
  --T "$T" \
  --n_obs "$N_OBS" \
  --omega "$OMEGA" \
  --seed "$SEED" \
  --bank_size "$BANK_P" \
  --bank_threads "$BANK_THREADS" \
  --particles "$PARTICLES" \
  --rounds "$ROUNDS" \
  --eps_quantile "$EPS_Q" \
  --min_acceptance "$MIN_ACC" \
  --proposal_cap_factor "$PROPOSAL_CAP_FACTOR" \
  --observed_csv "$OBS_CSV" \
  --results_dir "$OUT_DIR" \
  --nn_model "$NN_MODEL" \
  "${extra_args[@]}" \
  --prior_kc1a_lo 0.01 --prior_kc1a_hi 0.3 \
  --prior_c5a_lo 1e-5 --prior_c5a_hi 4e-4 \
  --prior_kbA20_lo 0.0005 --prior_kbA20_hi 0.005 \
  --prior_dose_lo 0.3 --prior_dose_hi 1.8

echo "done"
echo "results_dir=${OUT_DIR}"
echo "method_infer=${METHOD_INFER}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "A_infer=${A_INFER}"
echo "bank_P=${BANK_P}"
echo "seed=${SEED}"
echo "initial_particles_csv=${INITIAL_PARTICLES_CSV}"
echo "initial_epsilon=${INITIAL_EPSILON}"
echo "eps_quantile=${EPS_Q}"
echo "eps_quantile_after_switch=${EPS_Q_AFTER_SWITCH}"
echo "eps_quantile_switch_acceptance=${EPS_Q_SWITCH_ACCEPTANCE}"
echo "eps_quantile_switch_min_round=${EPS_Q_SWITCH_MIN_ROUND}"
echo "proposal_cap_factor=${PROPOSAL_CAP_FACTOR}"
echo "initial_box_lo=${INITIAL_BOX_LO}"
echo "initial_box_hi=${INITIAL_BOX_HI}"
