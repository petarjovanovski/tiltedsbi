#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J rep1m_stab
#SBATCH -o logs/rep1m_stab_%j.out
#SBATCH -e logs/rep1m_stab_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
cd "$PROJECT"

BUILD_DIR="${BUILD_DIR:-build-repressilator-summary-torch-cpu}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the trained-data directory}"
OUT_DIR="${OUT_DIR:-data/repressilator_inference_stability/repressilator_summary_stability_Aref10000_N5000_NN1M}"
OUT_FILE="${OUT_FILE:-truth_summaries_timed_full_grid.csv}"
N_PATHS="${N_PATHS:-5000}"
A_LIST="${A_LIST:-4,5,8,10,20,25,40,50,100,125,200}"
A_LIST="${A_LIST//:/,}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"

NN_MODEL="$DATA_DIR/lightning/rep_full4_regressor.pt"
test -x "$BUILD_DIR/repressilator_summary_stability"
test -f "$NN_MODEL"
mkdir -p "$OUT_DIR"

TORCH_LIB=$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib")')
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$BUILD_DIR/repressilator_summary_stability" \
    --nn-model "$NN_MODEL" \
    --out "$OUT_DIR/$OUT_FILE" \
    --theta "1,1000,20,2,5,1" \
    --x0 "0,40,0,20,0,60" \
    --A-list "$A_LIST" \
    --reference-A 10000 \
    --n-paths "$N_PATHS" \
    --threads "$THREADS" \
    --T 100 --obs-dt 2 --seed 7303

echo "A_list=$A_LIST"
echo "n_paths=$N_PATHS"
echo "output=$OUT_DIR/$OUT_FILE"
