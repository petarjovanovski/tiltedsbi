#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 0:30:00
#SBATCH -J hh_inf_obs
#SBATCH -o logs/hh_inf_obs_%j.out
#SBATCH -e logs/hh_inf_obs_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

T="${T:-150}"
H_REF="${H_REF:-0.0001}"
OBS_SEED="${OBS_SEED:-42}"
NM="${NM:-200}"
NH="${NH:-200}"
NN="${NN:-200}"
OBS_CSV="${OBS_CSV:-data/hh_inference_stability/hh_gNa_gK_T150_N200_native_emhref1e-4_P50_M1000_q30/observed/hh_observed_em_T150_h1e-4_N200_seed42.csv}"

./build/generate_hh_observed \
  --dt "$H_REF" \
  --T "$T" \
  --seed "$OBS_SEED" \
  --gNa 50 --gK 5 --gL 0.3 \
  --Nm "$NM" --Nh "$NH" --Nn "$NN" \
  --out "$OBS_CSV"

echo "observed_csv=${OBS_CSV}"
