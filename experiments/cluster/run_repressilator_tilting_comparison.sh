#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 06:00:00
#SBATCH -J rep_tilted_abc
#SBATCH -o logs/rep_tilted_abc_%j.out
#SBATCH -e logs/rep_tilted_abc_%j.err
# Repressilator (proteins observed, K = 20) bank ABC-SMC for
# (alpha, n, beta), one seed.
#   RUN_KIND=tilted   free-energy parameter guidance + rho-weighted tolerance
#                     (paper: seeds 71-75, CAP_FACTOR=200)
#   RUN_KIND=forward  forward bank ABC-SMC, distance-median tolerance
#                     (paper: seeds 53-57, CAP_FACTOR=100)
# Both start from h0 in initial_threshold.json (find_initial_threshold.py).
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
DATA_DIR="${DATA_DIR:-data/rep_partial_K20_A10_T10_N1M_wide}"
RESULT_DIR="${RESULT_DIR:-data/repressilator_tilting_experiment_main}"
BUILD_DIR="${BUILD_DIR:-build_torch}"
BANK_P="${BANK_P:-50}"
CAL_DIR="${CAL_DIR:-${DATA_DIR}/gaussian_calibration/tau_cached_P${BANK_P}_top0p5pct_iso}"
SEED="${SEED:?Set SEED}"
RUN_KIND="${RUN_KIND:?Set RUN_KIND to tilted or forward}"
THREADS="${SLURM_CPUS_PER_TASK:-48}"

CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"

test -x "${BUILD_DIR}/rep_guided_abc_smc"
test -f "${CAL_DIR}/tau_selected.txt"
H0="$(python -c "import json; print(json.load(open('${DATA_DIR}/initial_threshold.json'))['h0'])")"

case "$RUN_KIND" in
  tilted)
    OUT_DIR="${OUT_DIR:-${RESULT_DIR}/final_deterministic_controller_seed${SEED}}"
    CAP_FACTOR="${CAP_FACTOR:-200}"
    MODE_ARGS=(--threshold-rule rho-weighted-accepted-mean --parameter-guidance)
    ;;
  forward)
    OUT_DIR="${OUT_DIR:-${DATA_DIR}/rep_forward_rejection_nocap_abc_smc_N10000_R50_seed${SEED}_fixedh}"
    CAP_FACTOR="${CAP_FACTOR:-100}"
    MODE_ARGS=(--threshold-rule distance-median)
    ;;
  *) echo "RUN_KIND must be tilted or forward" >&2; exit 2 ;;
esac
if [[ -d "$OUT_DIR" ]]; then
  echo "Refusing to overwrite existing ${OUT_DIR}" >&2
  exit 3
fi

"./${BUILD_DIR}/rep_guided_abc_smc" \
  --data-dir "$DATA_DIR" \
  --calibration "$CAL_DIR" \
  --out-dir "$OUT_DIR" \
  "${MODE_ARGS[@]}" \
  --A 10 \
  --T 10 \
  --obs-dt 0.2 \
  --K 20 \
  --alpha0-fixed 1 \
  --x0 0 40 0 20 0 60 \
  --prior-alpha-lo 0 --prior-alpha-hi 10000 \
  --prior-n-lo 0 --prior-n-hi 40 \
  --prior-beta-lo 0 --prior-beta-hi 40 \
  --particles 10000 \
  --P "$BANK_P" \
  --rounds 50 \
  --threads "$THREADS" \
  --seed "$SEED" \
  --h0 "$H0" \
  --min-acceptance 0.015 \
  --cap-factor "$CAP_FACTOR"

echo "run_kind=${RUN_KIND} seed=${SEED} saved_out_dir=${OUT_DIR}"
