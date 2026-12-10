#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J nfkb_sumstab
#SBATCH -o logs/nfkb_sumstab_%j.out
#SBATCH -e logs/nfkb_sumstab_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
cd "$PROJECT"

DATA_DIR="${DATA_DIR:-data/nfkb_inference_stability/nfkb_final_full11_fixTNFKB_T200_nobs41_omega10000_sigma0_goldemAref10000Aprior10000_N300000_P50_M1000}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"
OUT_DIR="${OUT_DIR:-data/nfkb_inference_stability/nfkb_summary_stability_Aref10000_N1000}"
SCENARIO="${SCENARIO:?Set SCENARIO to truth or worst_prior}"
N_PATHS="${N_PATHS:-1000}"
A_LIST="${A_LIST:-40,32,25,20,16,10}"
A_LIST="${A_LIST//:/,}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
OUT_FILE="${OUT_FILE:-${SCENARIO}_summaries.csv}"
SKIP_REFERENCE="${SKIP_REFERENCE:-0}"

case "$SCENARIO" in
  truth)
    THETA="0.08,0.074,2.2e-5,0.0018,1.0"
    SEED=7301
    ;;
  worst_prior)
    # Maximin EuM/NDN error ratio over all displayed A values, selected from
    # 2,000 prior draws x 200 coupled paths before this summary experiment.
    THETA="0.08,0.2993908038710604,0.00010827650339826889,0.004544815013992464,1.2542964018056426"
    SEED=7302
    ;;
  *)
    echo "Unknown scenario: $SCENARIO" >&2
    exit 1
    ;;
esac

NN_MODEL="$DATA_DIR/lightning/nfkb_regressor.pt"
test -x "$BUILD_DIR/nfkb_summary_stability"
test -f "$NN_MODEL"
mkdir -p "$OUT_DIR"

EXTRA_ARGS=()
if [[ "$SKIP_REFERENCE" == "1" ]]; then
  EXTRA_ARGS+=(--skip-reference)
fi

TORCH_LIB="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$BUILD_DIR/nfkb_summary_stability" \
    --nn-model "$NN_MODEL" \
    --out "$OUT_DIR/$OUT_FILE" \
    --label "$SCENARIO" \
    --theta "$THETA" \
    --A-list "$A_LIST" \
    --reference-A 10000 \
    "${EXTRA_ARGS[@]}" \
    --n-paths "$N_PATHS" \
    --threads "$THREADS" \
    --T 200 --obs-dt 5 --omega 10000 --seed "$SEED"

echo "scenario=$SCENARIO"
echo "theta=$THETA"
echo "A_list=$A_LIST"
echo "n_paths=$N_PATHS"
echo "skip_reference=$SKIP_REFERENCE"
echo "output=$OUT_DIR/$OUT_FILE"
