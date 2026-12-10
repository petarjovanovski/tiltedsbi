#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 5:00:00
#SBATCH -J rep_bank_f4_A10000
#SBATCH -o logs/rep_bank_f4_A10000_%j.out
#SBATCH -e logs/rep_bank_f4_A10000_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-}"
CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

TORCH_LIB=$(python -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')")
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
METHOD_INFER="${METHOD_INFER:-em}"
A_INFER="${A_INFER:-${A_PRIOR}}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-100}"
OBS_DT="${OBS_DT:-2}"
SEED="${SEED:-42}"
BANK_P="${BANK_P:-50}"
BANK_THREADS="${BANK_THREADS:-${THREADS:-${SLURM_CPUS_PER_TASK:-48}}}"
ROUNDS="${ROUNDS:-20}"
PARTICLES="${PARTICLES:-1000}"
PROPOSAL_CAP_FACTOR="${PROPOSAL_CAP_FACTOR:-10000}"
EPS_Q="${EPS_Q:-0.5}"
INITIAL_EPSILON="${INITIAL_EPSILON:-}"
DATA_DIR="${DATA_DIR:-data/repressilator_inference_stability/repressilator_full4_k20_x0_40_20_60_T100_obs2_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"
BUILD_DIR="${BUILD_DIR:-build_torch}"

OBS_CSV="${OBS_CSV:-${DATA_DIR}/repressilator_observed_full_Aref${A_REF}.csv}"
NN_MODEL="${NN_MODEL:-${DATA_DIR}/lightning/rep_full4_regressor.pt}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/abc_direct_bank_${METHOD_INFER}_A${A_INFER}_P${BANK_P}_N${PARTICLES}_R${ROUNDS}_seed${SEED}}"

if [[ ! -f "$OBS_CSV" ]]; then
  echo "Missing observed CSV: $OBS_CSV" >&2
  exit 1
fi
if [[ ! -f "$NN_MODEL" ]]; then
  echo "Missing NN model: $NN_MODEL" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

INITIAL_ARGS=()

"./${BUILD_DIR}/repressilator_abc_experiment" \
  --method           "${METHOD_INFER}" \
  --A                "${A_INFER}" \
  --T                "${T}" \
  --obs_dt           "${OBS_DT}" \
  --rounds           "${ROUNDS}" \
  --particles        "${PARTICLES}" \
  --bank_size        "${BANK_P}" \
  --bank_threads     "${BANK_THREADS}" \
  --proposal_cap_factor "${PROPOSAL_CAP_FACTOR}" \
  --eps_quantile      "${EPS_Q}" \
  --seed             "${SEED}" \
  --observed_csv     "${OBS_CSV}" \
  --results_dir      "${OUT_DIR}" \
  --nn_model         "${NN_MODEL}" \
  "${INITIAL_ARGS[@]}" \
  --alpha0           1 \
  --alpha            1000 \
  --K                20 \
  --n                2 \
  --beta             5 \
  --gamma            1 \
  --M10              0 \
  --P10              40 \
  --M20              0 \
  --P20              20 \
  --M30              0 \
  --P30              60 \
  --prior_alpha0_lo  0 \
  --prior_alpha0_hi  10 \
  --prior_alpha_lo   500 \
  --prior_alpha_hi   2500 \
  --prior_n_lo       0 \
  --prior_n_hi       10 \
  --prior_beta_lo    0 \
  --prior_beta_hi    20

echo "done"
echo "results_dir=${OUT_DIR}"
echo "method_infer=${METHOD_INFER}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "A_infer=${A_INFER}"
echo "bank_P=${BANK_P}"
echo "proposal_cap_factor=${PROPOSAL_CAP_FACTOR}"
echo "eps_quantile=${EPS_Q}"
echo "initial_epsilon=${INITIAL_EPSILON}"
