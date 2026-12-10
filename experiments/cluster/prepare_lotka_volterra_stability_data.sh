#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 5:00:00
#SBATCH -J lv_prep_obsdt5
#SBATCH -o logs/lv_prep_obsdt5_%j.out
#SBATCH -e logs/lv_prep_obsdt5_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-100}"
OBS_DT="${OBS_DT:-5}"
SIGMA_OBS="${SIGMA_OBS:-0}"
DATA_SEED="${DATA_SEED:-${SEED:-42}}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
DATA_DIR="${DATA_DIR:-data/lv_inference_stability/lv_full3_x0_100_100_T100_obs5_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"

./build/lv_prepare_data \
  --method     "${METHOD_DATA}" \
  --A_ref      "${A_REF}" \
  --A_prior    "${A_PRIOR}" \
  --N_prior    "${N_PRIOR}" \
  --T          "${T}" \
  --obs_dt     "${OBS_DT}" \
  --seed       "${DATA_SEED}" \
  --threads    "${THREADS}" \
  --sigma_obs  "${SIGMA_OBS}" \
  --theta_mode full \
  --out_dir    "${DATA_DIR}"

echo "done"
echo "data_dir=${DATA_DIR}"
echo "method_data=${METHOD_DATA}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "N_prior=${N_PRIOR}"
echo "data_seed=${DATA_SEED}"
