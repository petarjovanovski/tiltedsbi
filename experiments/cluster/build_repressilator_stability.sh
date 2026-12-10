#!/bin/bash
#SBATCH -A lu2026-7-38
#SBATCH -p lu48
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -J rep1m_build
#SBATCH -o logs/rep1m_build_%j.out
#SBATCH -e logs/rep1m_build_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
CASR_CLEAN_PYTHON=1
CASR_VENV="${CASR_VENV:-$HOME/venvs/tiltedsbi-cpu}"
source "$PROJECT/experiments/cluster/cluster_environment.sh"
cd "$PROJECT"

BUILD_THREADS="${BUILD_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
BUILD_DIR="${BUILD_DIR:-build-repressilator-summary-torch-cpu}"
TORCH_CMAKE=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')

cmake -S . -DBUILD_EXPERIMENTS=ON -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_TORCH=ON \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE"
cmake --build "$BUILD_DIR" \
  --target repressilator_prepare_data repressilator_summary_stability \
  -- -j"$BUILD_THREADS"

echo "build_dir=$BUILD_DIR"
