#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 5:00:00
#SBATCH -J nfkb_prep
#SBATCH -o logs/nfkb_prep_%j.out
#SBATCH -e logs/nfkb_prep_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

A_PRIOR="${A_PRIOR:-${A:-10000}}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-200}"
N_OBS="${N_OBS:-41}"
OMEGA="${OMEGA:-10000}"
DATA_SEED="${DATA_SEED:-${SEED:-42}}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
DATA_DIR="${DATA_DIR:-data/nfkb_inference_stability/nfkb_full11_T200_nobs41_omega10000_sigma0_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}}"

./build/nfkb_prepare_full11_data \
  --method "$METHOD_DATA" \
  --A_ref "$A_REF" \
  --A_prior "$A_PRIOR" \
  --N_prior "$N_PRIOR" \
  --T "$T" \
  --n_obs "$N_OBS" \
  --omega "$OMEGA" \
  --seed "$DATA_SEED" \
  --threads "$THREADS" \
  --out_dir "$DATA_DIR" \
  --prior_kc1a_lo 0.01 --prior_kc1a_hi 0.3 \
  --prior_c5a_lo 1e-5 --prior_c5a_hi 4e-4 \
  --prior_kbA20_lo 0.0005 --prior_kbA20_hi 0.005 \
  --prior_dose_lo 0.3 --prior_dose_hi 1.8

echo "done"
echo "data_dir=${DATA_DIR}"
echo "method_data=${METHOD_DATA}"
echo "A_ref=${A_REF}"
echo "A_prior=${A_PRIOR}"
echo "N_prior=${N_PRIOR}"
echo "T=${T}"
echo "N_obs=${N_OBS}"
echo "omega=${OMEGA}"
