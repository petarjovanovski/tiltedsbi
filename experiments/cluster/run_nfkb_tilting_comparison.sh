#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J nfkb_tilted_abc
#SBATCH -o logs/nfkb_tilted_abc_%j.out
#SBATCH -e logs/nfkb_tilted_abc_%j.err
# NF-kB (11 species observed, TNFKB fixed) bank ABC-SMC for
# (kc1a, c5a, kbA20, dose), NDN noise–drift–noise paths, one seed.
#   RUN_KIND=tilted   free-energy parameter guidance + rho-weighted tolerance
#                     (paper: seeds 71-75, CAP_FACTOR=200)
#   RUN_KIND=forward  forward bank ABC-SMC, distance-median tolerance
#                     (paper: seeds 61-65, CAP_FACTOR=100)
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
DATA_DIR="${DATA_DIR:-data/nfkb_tilting_experiment_main}"
BUILD_DIR="${BUILD_DIR:-build_torch}"
BANK_P="${BANK_P:-50}"
CAL_DIR="${CAL_DIR:-${DATA_DIR}/gaussian_calibration/tau_cached_P${BANK_P}_top500_medianR0p5}"
SEED="${SEED:?Set SEED}"
RUN_KIND="${RUN_KIND:?Set RUN_KIND to tilted or forward}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"

CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

test -x "${BUILD_DIR}/nfkb_guided_abc_smc"
test -f "${DATA_DIR}/lightning/nfkb_regressor.pt"
test -f "${CAL_DIR}/tau_selected.txt"

case "$RUN_KIND" in
  tilted)
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/final_deterministic_controller_seed${SEED}}"
    CAP_FACTOR="${CAP_FACTOR:-200}"
    MODE_ARGS=(--threshold-rule rho-weighted-accepted-mean --parameter-guidance)
    ;;
  forward)
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/forward_distance_median_seed${SEED}}"
    CAP_FACTOR="${CAP_FACTOR:-100}"
    MODE_ARGS=(--threshold-rule distance-median)
    ;;
  *) echo "RUN_KIND must be tilted or forward" >&2; exit 2 ;;
esac
if [[ -d "$OUT_DIR" ]]; then
  echo "Refusing to overwrite existing ${OUT_DIR}" >&2
  exit 3
fi

"./${BUILD_DIR}/nfkb_guided_abc_smc" \
  --data-dir "$DATA_DIR" \
  --calibration "$CAL_DIR" \
  --out-dir "$OUT_DIR" \
  "${MODE_ARGS[@]}" \
  --particles 10000 \
  --P "$BANK_P" \
  --rounds 50 \
  --A 40 \
  --T 200 \
  --obs-dt 5 \
  --omega 10000 \
  --threads "$THREADS" \
  --seed "$SEED" \
  --min-acceptance 0.015 \
  --cap-factor "$CAP_FACTOR" \
  --prior-kc1a-lo 0.01 --prior-kc1a-hi 1.0 \
  --prior-c5a-lo 1e-5 --prior-c5a-hi 6e-4 \
  --prior-kbA20-lo 5e-4 --prior-kbA20-hi 8e-3 \
  --prior-dose-lo 0.1 --prior-dose-hi 3.0

echo "run_kind=${RUN_KIND} seed=${SEED} saved_out_dir=${OUT_DIR}"
