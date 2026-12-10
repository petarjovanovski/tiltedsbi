#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 5:00:00
#SBATCH -J rep_prep_f4_A10000
#SBATCH -o logs/rep_prep_f4_A10000_%j.out
#SBATCH -e logs/rep_prep_f4_A10000_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-100}"
OBS_DT="${OBS_DT:-2}"
SEED="${SEED:-42}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
DATA_DIR="${DATA_DIR:-data/repressilator_inference_stability/repressilator_full4_k20_x0_40_20_60_T100_obs2_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"

./build/repressilator_prepare_data \
  --A_ref            "${A_REF}" \
  --A_prior          "${A_PRIOR}" \
  --T                "${T}" \
  --obs_dt           "${OBS_DT}" \
  --N_prior          "${N_PRIOR}" \
  --seed             "${SEED}" \
  --threads          "${THREADS}" \
  --K                20 \
  --gamma            1 \
  --alpha0           1 \
  --alpha            1000 \
  --n                2 \
  --beta             5 \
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
  --prior_beta_hi    20 \
  --out_dir          "${DATA_DIR}"

echo "done"
echo "data_dir=${DATA_DIR}"
echo "method_data=${METHOD_DATA}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "N_prior=${N_PRIOR}"
