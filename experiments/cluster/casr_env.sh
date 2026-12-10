#!/bin/bash

# Common Slurm setup for CASR cluster jobs. Source this from job scripts after
# setting any CASR_* overrides that are specific to the job.

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

if command -v module >/dev/null 2>&1; then
  if [[ "${CASR_PURGE_MODULES:-0}" == "1" ]]; then
    module --force purge
  fi
  CASR_MODULE_TREE="${CASR_MODULE_TREE-SoftwareTree/Milan}"
  CASR_GCC_MODULE="${CASR_GCC_MODULE-GCC/12.3.0}"
  if [[ -n "$CASR_MODULE_TREE" ]]; then
    module load "$CASR_MODULE_TREE"
  fi
  if [[ -n "$CASR_GCC_MODULE" ]]; then
    module load "$CASR_GCC_MODULE"
  fi
  for casr_module in ${CASR_EXTRA_MODULES:-}; do
    module load "$casr_module"
  done
fi

if [[ "${CASR_CLEAN_PYTHON:-0}" == "1" ]]; then
  unset PYTHONPATH PYTHONHOME
  export PYTHONNOUSERSITE=1
fi

if [[ -n "${CASR_VENV:-}" ]]; then
  source "$CASR_VENV/bin/activate"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-local}}"
mkdir -p "$MPLCONFIGDIR"
