#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

REP_TRAIN_JOB="${REP_TRAIN_JOB:-}"
NFKB_TRAIN_JOB="${NFKB_TRAIN_JOB:-}"
BUILD_DIR="${BUILD_DIR:-build-stability-bankavg-torch-cpu}"
rep_dependency="${REP_TRAIN_JOB:+--dependency=afterok:${REP_TRAIN_JOB}}"
nfkb_dependency="${NFKB_TRAIN_JOB:+--dependency=afterok:${NFKB_TRAIN_JOB}}"
SEED="${SEED:-42}"

REP_DATA_DIR="data/repressilator_inference_stability/repressilator_summary_retrain_full4_k20_x0_40_20_60_T100_obs2_sigma0_goldemAref10000Aprior10000_N1000000"
NFKB_DATA_DIR="data/nfkb_inference_stability/nfkb_summary_retrain_full11_fixTNFKB_T200_nobs41_omega10000_goldemAref10000Aprior10000_N1000000"

rep_array=$(sbatch --parsable \
  ${rep_dependency:+"$rep_dependency"} \
  --array=0-7%4 \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G \
  --time=10:00:00 --job-name=rep1m_post \
  --output=logs/rep1m_post_%A_%a.out \
  --error=logs/rep1m_post_%A_%a.err \
  --export="ALL,MODEL=rep,BUILD_DIR=${BUILD_DIR},DATA_DIR=${REP_DATA_DIR},SEED=${SEED}" \
  scripts/cluster/run_summary_retrained_posterior_task.sh)

rep_ref_dir="${REP_DATA_DIR}/posterior_bankavg_q25q50_M10000_P50_seed${SEED}/em_A1000_reference"
rep_ref=$(sbatch --parsable \
  ${rep_dependency:+"$rep_dependency"} \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G \
  --time=18:00:00 --job-name=rep1m_ref \
  --output=logs/rep1m_ref_%j.out --error=logs/rep1m_ref_%j.err \
  --export="ALL,BUILD_DIR=${BUILD_DIR},DATA_DIR=${REP_DATA_DIR},OUT_DIR=${rep_ref_dir},METHOD_DATA=em,METHOD_INFER=em,A_PRIOR=10000,A_REF=10000,A_INFER=1000,N_PRIOR=1000000,T=100,OBS_DT=2,SEED=${SEED},BANK_P=50,BANK_THREADS=48,PARTICLES=10000,ROUNDS=40,PROPOSAL_CAP_FACTOR=200,EPS_Q=0.25,EPS_Q_AFTER_SWITCH=0.50,EPS_Q_SWITCH_ACCEPTANCE=0.10,EPS_Q_SWITCH_MIN_ROUND=10" \
  scripts/cluster/run_rep_direct_bank_abc_full4_A10000.sh)

nfkb_array=$(sbatch --parsable \
  ${nfkb_dependency:+"$nfkb_dependency"} \
  --array=0-9%4 \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G \
  --time=12:00:00 --job-name=nfkb1m_post \
  --output=logs/nfkb1m_post_%A_%a.out \
  --error=logs/nfkb1m_post_%A_%a.err \
  --export="ALL,MODEL=nfkb,BUILD_DIR=${BUILD_DIR},DATA_DIR=${NFKB_DATA_DIR},SEED=${SEED}" \
  scripts/cluster/run_summary_retrained_posterior_task.sh)

nfkb_ref_dir="${NFKB_DATA_DIR}/posterior_bankavg_q25q50_M10000_P50_seed${SEED}/em_A1000_reference"
nfkb_ref=$(sbatch --parsable \
  ${nfkb_dependency:+"$nfkb_dependency"} \
  --account=lu2026-7-38 --partition=lu48 \
  --nodes=1 --ntasks=1 --cpus-per-task=48 --mem=32G \
  --time=24:00:00 --job-name=nfkb1m_ref \
  --output=logs/nfkb1m_ref_%j.out --error=logs/nfkb1m_ref_%j.err \
  --export="ALL,BUILD_DIR=${BUILD_DIR},DATA_DIR=${NFKB_DATA_DIR},OUT_DIR=${nfkb_ref_dir},METHOD_DATA=em,METHOD_INFER=em,A_PRIOR=10000,A_REF=10000,A_INFER=1000,N_PRIOR=1000000,T=200,N_OBS=41,OMEGA=10000,SEED=${SEED},BANK_P=50,BANK_THREADS=48,PARTICLES=10000,ROUNDS=40,MIN_ACC=0.015,PROPOSAL_CAP_FACTOR=200,EPS_Q=0.25,EPS_Q_AFTER_SWITCH=0.50,EPS_Q_SWITCH_ACCEPTANCE=0.10,EPS_Q_SWITCH_MIN_ROUND=10" \
  scripts/cluster/run_nfkb_direct_bank_full11_A10000.sh)

cat <<EOF
Repressilator posterior array: ${rep_array} (8 tasks, max 4 concurrent)
Repressilator A=1000 reference: ${rep_ref}
NFkB posterior array: ${nfkb_array} (10 tasks, max 4 concurrent)
NFkB A=1000 reference: ${nfkb_ref}
seed=${SEED}
EOF
