#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -J nfkb_tilt_prep
#SBATCH -o logs/nfkb_tilt_prep_%j.out
#SBATCH -e logs/nfkb_tilt_prep_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

DATA_DIR="${DATA_DIR:-data/nfkb_tilting_experiment_main}"
BUILD_DIR="${BUILD_DIR:-build-nfkb-tilting}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
BUILD_THREADS="${BUILD_THREADS:-20}"

mkdir -p "$BUILD_DIR"
(
  cd "$BUILD_DIR"
  cmake .. -DBUILD_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release
)
cmake --build "$BUILD_DIR" --target nfkb_prepare_full11_data -- -j"$BUILD_THREADS"

"./${BUILD_DIR}/nfkb_prepare_full11_data" \
  --method kickdriftkick \
  --A_ref 40 \
  --A_prior 40 \
  --N_prior 1000000 \
  --T 200 \
  --n_obs 41 \
  --omega 10000 \
  --seed 42 \
  --threads "$THREADS" \
  --out_dir "$DATA_DIR" \
  --prior_kc1a_lo 0.01 --prior_kc1a_hi 1.0 \
  --prior_c5a_lo 1e-5 --prior_c5a_hi 6e-4 \
  --prior_kbA20_lo 5e-4 --prior_kbA20_hi 8e-3 \
  --prior_dose_lo 0.1 --prior_dose_hi 3.0

echo "data_dir=${DATA_DIR}"
