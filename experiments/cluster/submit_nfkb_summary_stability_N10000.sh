#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"
DATA_DIR="${DATA_DIR:-data/nfkb_inference_stability/nfkb_summary_retrain_full11_fixTNFKB_T200_nobs41_omega10000_goldemAref10000Aprior10000_N1000000}"
OUT_DIR="${OUT_DIR:-data/nfkb_inference_stability/nfkb_summary_stability_Aref10000_N10000_NN1M}"

job_id=$(sbatch --parsable \
  --array=0-20%8 \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G \
  --time=00:30:00 --job-name=nfkb_sum10k \
  --output=logs/nfkb_sum10k_%A_%a.out \
  --error=logs/nfkb_sum10k_%A_%a.err \
  --export="ALL,PROJECT=${PROJECT},BUILD_DIR=${BUILD_DIR},DATA_DIR=${DATA_DIR},OUT_DIR=${OUT_DIR}" \
  experiments/cluster/run_nfkb_summary_stability_N10000_task.sh)

echo "Submitted NF-kB 10,000-path summary scan: ${job_id}"
echo "A values: 10 16 20 25 32 40 50 64 80 100 125 160 200 250 400 500 800 1000 2000 5000 10000"
echo "Output: ${OUT_DIR}"
