#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -J nfkb_tilt_cal
#SBATCH -o logs/nfkb_tilt_cal_%j.out
#SBATCH -e logs/nfkb_tilt_cal_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-}"
CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

DATA_DIR="${DATA_DIR:-data/nfkb_tilting_experiment_main}"
BUILD_DIR="${BUILD_DIR:-build-nfkb-tilting-torch-cpu}"
GAUSSIAN_DIR="${DATA_DIR}/gaussian_calibration"
TAU_DIR="${GAUSSIAN_DIR}/tau_cached_P50_top500_medianR0p5"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
BUILD_THREADS="${BUILD_THREADS:-20}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
TORCH_CMAKE="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

mkdir -p "$BUILD_DIR"
(
  cd "$BUILD_DIR"
  cmake .. -DBUILD_EXPERIMENTS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_TORCH=ON \
    -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
)
cmake --build "$BUILD_DIR" \
  --target nfkb_fit_whitening nfkb_calibrate_tau nfkb_guided_abc_smc \
  -- -j"$BUILD_THREADS"

"./${BUILD_DIR}/nfkb_fit_whitening" \
  --data-dir "$DATA_DIR" \
  --out-dir "$GAUSSIAN_DIR" \
  --h-quantile 0.5 \
  --subset-frac 0.001 \
  --bank-n 500

"./${BUILD_DIR}/nfkb_calibrate_tau" \
  --data-dir "$DATA_DIR" \
  --calibration "$GAUSSIAN_DIR" \
  --prior-csv "${GAUSSIAN_DIR}/prior_diagnostics.csv" \
  --out-dir "$TAU_DIR" \
  --P 50 \
  --A 40 \
  --T 200 \
  --obs-dt 5 \
  --omega 10000 \
  --seed 4203 \
  --elite-max 500 \
  --rho-good 0.5 \
  --threads "$THREADS"

echo "tau_dir=${TAU_DIR}"
