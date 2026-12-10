#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -t 0:30:00
#SBATCH -J lv_torch_obsdt5
#SBATCH -o logs/lv_torch_obsdt5_%j.out
#SBATCH -e logs/lv_torch_obsdt5_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_EXTRA_MODULES="${CASR_EXTRA_MODULES-}"
CASR_CLEAN_PYTHON="${CASR_CLEAN_PYTHON:-1}"
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"

BUILD_THREADS="${BUILD_THREADS:-${SLURM_CPUS_PER_TASK:-20}}"

TORCH_CMAKE=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
TORCH_LIB=$(python -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')")
export LD_LIBRARY_PATH="${TORCH_LIB}:${LD_LIBRARY_PATH:-}"
echo "Torch cmake prefix: ${TORCH_CMAKE}"
echo "Torch lib dir: ${TORCH_LIB}"

mkdir -p build_torch
rm -f build_torch/CMakeCache.txt
rm -rf build_torch/CMakeFiles
cd build_torch
cmake .. -DBUILD_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release \
         -DUSE_TORCH=ON \
         -DCMAKE_PREFIX_PATH="${TORCH_CMAKE}"
cd ..

cmake --build build_torch --target abc_experiment -- -j"${BUILD_THREADS}"

echo "build done: $(./build_torch/abc_experiment --help 2>&1 | head -1 || true)"
