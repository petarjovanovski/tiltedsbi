#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -J hh_sum_N200
#SBATCH -o logs/hh_sum_N200_%j.out
#SBATCH -e logs/hh_sum_N200_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
cd "$PROJECT"

OUT_DIR="${OUT_DIR:-data/compare_sweep/hh_compare_summary_native_gNa50_gK5_N200_10000paths}"
T="${T:-150}"
H_REF="${H_REF:-0.0001}"
H_LIST="${H_LIST:-0.01,0.02,0.05,0.1,0.2,0.5}"
N_PATHS="${N_PATHS:-10000}"
SEED0="${SEED0:-1}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-48}}"

mkdir -p build "$OUT_DIR/per_seed" logs
cmake -S . -DBUILD_EXPERIMENTS=ON -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hh_compare -- -j"$WORKERS"

export PROJECT OUT_DIR T H_REF H_LIST
run_seed() {
  local seed="$1"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$PROJECT/build/hh_compare" \
      --T "$T" \
      --seed "$seed" \
      --h_ref "$H_REF" \
      --h_list "$H_LIST" \
      --gNa 50 --gK 5 --gL 0.3 \
      --Nm 200 --Nh 200 --Nn 200 \
      --summary_csv "$OUT_DIR/per_seed/seed_${seed}.csv" \
      >/dev/null
}
export -f run_seed

seq "$SEED0" "$((SEED0 + N_PATHS - 1))" \
  | xargs -n1 -P "$WORKERS" bash -c 'run_seed "$1"' _

ALL_CSV="$OUT_DIR/hh_compare_summary_all.csv"
FIRST_FILE="$OUT_DIR/per_seed/seed_${SEED0}.csv"
echo "seed,$(head -n 1 "$FIRST_FILE")" > "$ALL_CSV"
for ((seed=SEED0; seed<SEED0 + N_PATHS; ++seed)); do
  tail -n +2 "$OUT_DIR/per_seed/seed_${seed}.csv" \
    | awk -v s="$seed" 'BEGIN{FS=OFS=","} {print s, $0}' \
    >> "$ALL_CSV"
done

expected_rows=$((1 + N_PATHS * 6 * 4))
actual_rows=$(wc -l < "$ALL_CSV")
if [[ "$actual_rows" -ne "$expected_rows" ]]; then
  echo "Unexpected merged row count: got $actual_rows, expected $expected_rows" >&2
  exit 1
fi

echo "completed_paths=$N_PATHS"
echo "merged_csv=$ALL_CSV"
