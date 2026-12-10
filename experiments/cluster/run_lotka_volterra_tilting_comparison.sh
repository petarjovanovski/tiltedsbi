#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 24
#SBATCH -t 06:00:00
#SBATCH -J lv_tilted_abc
#SBATCH -o logs/lv_tilted_abc_%j.out
#SBATCH -e logs/lv_tilted_abc_%j.err
# Lotka--Volterra theta2 (sigma_obs = 10) bank ABC-SMC, one seed.
#   RUN_KIND=tilted   free-energy parameter guidance + rho-weighted tolerance
#                     (paper: seeds 71-75, CAP_FACTOR=200)
#   RUN_KIND=forward  forward bank ABC-SMC, distance-median tolerance
#                     (paper: seeds 60-64, CAP_FACTOR=50)
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
DATA_DIR="${DATA_DIR:-data/lv_tilting_experiment_main_sigma10}"
BUILD_DIR="${BUILD_DIR:-build_torch}"
BANK_P="${BANK_P:-50}"
ELITE_COUNT="${ELITE_COUNT:-500}"
SIGMA_OBS="${SIGMA_OBS:-10}"
SEED="${SEED:?Set SEED}"
RUN_KIND="${RUN_KIND:?Set RUN_KIND to tilted or forward}"
THREADS="${SLURM_CPUS_PER_TASK:-24}"
CAL_DIR="${DATA_DIR}/gaussian_calibration/tau_cached_P${BANK_P}_top${ELITE_COUNT}_medianR0p5"

CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

test -x "${BUILD_DIR}/lv_guided_abc_smc"
test -f "${DATA_DIR}/lightning/lv_regressor.pt"
test -f "${CAL_DIR}/tau_selected.txt"

case "$RUN_KIND" in
  tilted)
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/final_deterministic_controller_seed${SEED}}"
    CAP_FACTOR="${CAP_FACTOR:-200}"
    MODE_ARGS=(--threshold-rule rho-weighted-accepted-mean --parameter-guidance)
    ;;
  forward)
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/lv_theta2_forward_sigma10_N10000_R50_seed${SEED}}"
    CAP_FACTOR="${CAP_FACTOR:-50}"
    MODE_ARGS=(--threshold-rule distance-median)
    ;;
  *) echo "RUN_KIND must be tilted or forward" >&2; exit 2 ;;
esac
if [[ -d "$OUT_DIR" ]]; then
  echo "Refusing to overwrite existing ${OUT_DIR}" >&2
  exit 3
fi

"./${BUILD_DIR}/lv_guided_abc_smc" \
  --data-dir "$DATA_DIR" \
  --calibration "$CAL_DIR" \
  --out-dir "$OUT_DIR" \
  "${MODE_ARGS[@]}" \
  --theta1 0.5 \
  --theta3 0.3 \
  --prior-theta2-lo 0.0005 \
  --prior-theta2-hi 0.01 \
  --A 10 \
  --T 50 \
  --obs-dt 1 \
  --sigma-obs "$SIGMA_OBS" \
  --particles 10000 \
  --P "$BANK_P" \
  --rounds 50 \
  --threads "$THREADS" \
  --seed "$SEED" \
  --min-acceptance 0.015 \
  --cap-factor "$CAP_FACTOR"

echo "run_kind=${RUN_KIND} seed=${SEED} saved_out_dir=${OUT_DIR}"
