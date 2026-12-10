#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -t 0:30:00
#SBATCH -J hh_ba_build
#SBATCH -o logs/hh_ba_build_%j.out
#SBATCH -e logs/hh_ba_build_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-CMake/3.12.1}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

BUILD_THREADS="${BUILD_THREADS:-${SLURM_CPUS_PER_TASK:-20}}"

cmake -S . -DBUILD_EXPERIMENTS=ON -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target generate_hh_observed -- -j"${BUILD_THREADS}"
cmake --build build --target hh_prepare_summary_data -- -j"${BUILD_THREADS}"
cmake --build build --target hh_fit_whitening -- -j"${BUILD_THREADS}"
cmake --build build --target hh_guided_abc_smc -- -j"${BUILD_THREADS}"

echo "build done"
