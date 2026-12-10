#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -t 0:30:00
#SBATCH -J lv_build_obsdt5
#SBATCH -o logs/lv_build_obsdt5_%j.out
#SBATCH -e logs/lv_build_obsdt5_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

BUILD_THREADS="${BUILD_THREADS:-${SLURM_CPUS_PER_TASK:-20}}"

mkdir -p build
cd build
cmake .. -DBUILD_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release
cd ..

cmake --build build --target lv_prepare_data -- -j"${BUILD_THREADS}"

echo "build done: $(./build/lv_prepare_data --help 2>&1 | head -1 || true)"
