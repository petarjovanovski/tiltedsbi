#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

STAGE="${STAGE:?Set STAGE to prepare, train, calibrate, or scan}"

DATA_DIR="${DATA_DIR:-data/lv_tilting_experiment_main_sigma10}"
METHOD="${METHOD:-stranglt}"
T="${T:-50}"
OBS_DT="${OBS_DT:-1}"
A_REF="${A_REF:-10}"
A_PRIOR="${A_PRIOR:-10}"
A_BANK="${A_BANK:-10}"
SIGMA_OBS="${SIGMA_OBS:-10}"
N_PRIOR="${N_PRIOR:-300000}"
TIMEPOINTS="${TIMEPOINTS:-51}"
DATA_SEED="${DATA_SEED:-38}"

THETA1="${THETA1:-0.5}"
THETA2="${THETA2:-0.0025}"
THETA3="${THETA3:-0.3}"
THETA2_LO="${THETA2_LO:-0.0005}"
THETA2_HI="${THETA2_HI:-0.01}"
X0_PREY="${X0_PREY:-100}"
X0_PREDATOR="${X0_PREDATOR:-100}"

BANK_P="${BANK_P:-50}"
ELITE_COUNT="${ELITE_COUNT:-500}"
RHO_GOOD="${RHO_GOOD:-0.5}"
CALIBRATION_SEED="${CALIBRATION_SEED:-4201}"
SCAN_N="${SCAN_N:-50000}"
SCAN_THETA_SEED="${SCAN_THETA_SEED:-4202}"
SCAN_BANK_SEED="${SCAN_BANK_SEED:-4203}"

GAUSSIAN_DIR="${GAUSSIAN_DIR:-${DATA_DIR}/gaussian_calibration}"
TAU_DIR="${TAU_DIR:-${GAUSSIAN_DIR}/tau_cached_P${BANK_P}_top${ELITE_COUNT}_medianR0p5}"
SCAN_DIR="${SCAN_DIR:-${TAU_DIR}/prior_scan_N${SCAN_N}}"

case "$STAGE" in
  prepare)
    CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
    source "$PROJECT/experiments/cluster/cluster_environment.sh"
    THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
    BUILD_THREADS="${BUILD_THREADS:-20}"

    cmake -S . -DBUILD_EXPERIMENTS=ON -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target lv_prepare_data -- -j"${BUILD_THREADS}"
    ./build/lv_prepare_data \
      --method "$METHOD" \
      --theta_mode theta2 \
      --A_ref "$A_REF" \
      --A_prior "$A_PRIOR" \
      --N_prior "$N_PRIOR" \
      --T "$T" \
      --obs_dt "$OBS_DT" \
      --seed "$DATA_SEED" \
      --threads "$THREADS" \
      --sigma_obs "$SIGMA_OBS" \
      --theta1 "$THETA1" \
      --theta2 "$THETA2" \
      --theta3 "$THETA3" \
      --x0_prey "$X0_PREY" \
      --x0_predator "$X0_PREDATOR" \
      --prior_theta2_lo "$THETA2_LO" \
      --prior_theta2_hi "$THETA2_HI" \
      --out_dir "$DATA_DIR"
    ;;

  train)
    CASR_MODULE_TREE="${CASR_MODULE_TREE:-}"
    CASR_GCC_MODULE="${CASR_GCC_MODULE:-}"
    CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
    CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi}"
    source "$PROJECT/experiments/cluster/cluster_environment.sh"

    X_BIN="${DATA_DIR}/prior_x_N${N_PRIOR}_D2_T${TIMEPOINTS}.bin"
    THETA_BIN="${DATA_DIR}/prior_theta_N${N_PRIOR}_P1.bin"
    NN_DIR="${DATA_DIR}/lightning"
    python "$PROJECT/scripts/training/train_summary_network.py" \
      --x-bin "$X_BIN" \
      --theta-bin "$THETA_BIN" \
      --out-dir "$NN_DIR" \
      --torchscript-name lv_regressor.pt \
      --epochs "${NN_EPOCHS:-1000}" \
      --patience "${NN_PATIENCE:-20}" \
      --seed "${NN_SEED:-42}" \
      --batch-size-train "${NN_BATCH_TRAIN:-1024}" \
      --batch-size-val "${NN_BATCH_VAL:-256}" \
      --num-workers "${NN_WORKERS:-6}" \
      --accelerator gpu \
      --devices 1 \
      --precision 32-true \
      --log-input \
      --log-target
    if [[ -f "${NN_DIR}/nfkb_pen_best.ckpt" ]]; then
      cp "${NN_DIR}/nfkb_pen_best.ckpt" "${NN_DIR}/lv_theta2_pen_best.ckpt"
    fi
    ;;

  calibrate|scan)
    CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-}"
    CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
    CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
    source "$PROJECT/experiments/cluster/cluster_environment.sh"
    THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
    BUILD_THREADS="${BUILD_THREADS:-20}"
    BUILD_TORCH_DIR="${BUILD_TORCH_DIR:-build-lv-theta2-torch-cpu}"
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1

    TORCH_CMAKE="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
    TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
    export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"
    cmake -S . -DBUILD_EXPERIMENTS=ON -B "$BUILD_TORCH_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DUSE_TORCH=ON \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
    cmake --build "$BUILD_TORCH_DIR" \
      --target lv_fit_whitening lv_calibrate_tau lv_guided_abc_smc \
      -- -j"${BUILD_THREADS}"

    if [[ "$STAGE" == "calibrate" ]]; then
      "./${BUILD_TORCH_DIR}/lv_fit_whitening" \
        --data-dir "$DATA_DIR" \
        --out-dir "$GAUSSIAN_DIR" \
        --bank-n "$ELITE_COUNT"

      "./${BUILD_TORCH_DIR}/lv_calibrate_tau" \
        --data-dir "$DATA_DIR" \
        --calibration "$GAUSSIAN_DIR" \
        --prior-csv "${GAUSSIAN_DIR}/prior_diagnostics.csv" \
        --theta1 "$THETA1" \
        --theta3 "$THETA3" \
        --P "$BANK_P" \
        --A "$A_BANK" \
        --T "$T" \
        --obs_dt "$OBS_DT" \
        --sigma-obs "$SIGMA_OBS" \
        --seed "$CALIBRATION_SEED" \
        --rho-good "$RHO_GOOD" \
        --elite-frac 1 \
        --elite-max "$ELITE_COUNT" \
        --threads "$THREADS" \
        --out-dir "$TAU_DIR"
    else
      mkdir -p "$SCAN_DIR"
      THETA_CSV="${SCAN_DIR}/prior_theta2.csv"
      python - "$THETA_CSV" "$SCAN_N" "$SCAN_THETA_SEED" \
        "$THETA2_LO" "$THETA2_HI" <<'PY'
import csv
import random
import sys

path, n, seed, lo, hi = sys.argv[1:]
rng = random.Random(int(seed))
with open(path, "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["theta2"])
    for _ in range(int(n)):
        writer.writerow([rng.uniform(float(lo), float(hi))])
PY
      TAU_INTERNAL="$(cat "${TAU_DIR}/tau_selected.txt")"
      "./${BUILD_TORCH_DIR}/lv_calibrate_tau" \
        --data-dir "$DATA_DIR" \
        --calibration "$GAUSSIAN_DIR" \
        --prior-csv "${GAUSSIAN_DIR}/prior_diagnostics.csv" \
        --theta-csv "$THETA_CSV" \
        --theta1 "$THETA1" \
        --theta3 "$THETA3" \
        --P "$BANK_P" \
        --A "$A_BANK" \
        --T "$T" \
        --obs_dt "$OBS_DT" \
        --sigma-obs "$SIGMA_OBS" \
        --seed "$SCAN_BANK_SEED" \
        --rho-good "$RHO_GOOD" \
        --tau "$TAU_INTERNAL" \
        --threads "$THREADS" \
        --out-dir "$SCAN_DIR"
    fi
    ;;

  *)
    echo "Unknown STAGE=$STAGE" >&2
    exit 2
    ;;
esac

echo "stage=${STAGE} complete"
echo "data_dir=${DATA_DIR}"
echo "sigma_obs=${SIGMA_OBS}"
