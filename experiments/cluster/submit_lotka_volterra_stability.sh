#!/bin/bash
set -euo pipefail

PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$HOME/CASRProject}}"
cd "$PROJECT"
mkdir -p logs

A_PRIOR="${A_PRIOR:-10000}"
A_REF="${A_REF:-${A_PRIOR}}"
METHOD_DATA="${METHOD_DATA:-em}"
N_PRIOR="${N_PRIOR:-300000}"
T="${T:-100}"
OBS_DT="${OBS_DT:-2}"
SIGMA_OBS="${SIGMA_OBS:-0}"
DATA_SEED="${DATA_SEED:-42}"
BASE_SEED="${BASE_SEED:-42}"
TIMEPOINTS="${TIMEPOINTS:-51}"

BANK_P="${BANK_P:-50}"
BANK_THREADS="${BANK_THREADS:-48}"
PARTICLES="${PARTICLES:-10000}"
ROUNDS="${ROUNDS:-40}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"

A_CHOICES="${A_CHOICES:-200 10 4 2}"
METHODS="${METHODS:-em stranglt ltlt kickdriftkick}"
SEEDS="${SEEDS:-42 43 44 45 46}"

SUBMIT_REF="${SUBMIT_REF:-1}"
REF_METHOD="${REF_METHOD:-em}"
REF_A="${REF_A:-10000}"
REF_SEED="${REF_SEED:-424242}"
REF_PARTICLES="${REF_PARTICLES:-1000}"
REF_ROUNDS="${REF_ROUNDS:-40}"
REF_TIME_LIMIT="${REF_TIME_LIMIT:-24:00:00}"

DATA_DIR="${DATA_DIR:-data/lv_inference_stability/lv_final_obsdt2_T${T}_sigma${SIGMA_OBS}_gold${METHOD_DATA}Aref${A_REF}Aprior${A_PRIOR}_N${N_PRIOR}_P${BANK_P}_M${PARTICLES}}"

export_base="ALL,A_PRIOR=${A_PRIOR},A_REF=${A_REF},METHOD_DATA=${METHOD_DATA},N_PRIOR=${N_PRIOR},T=${T},OBS_DT=${OBS_DT},SIGMA_OBS=${SIGMA_OBS},DATA_SEED=${DATA_SEED},TIMEPOINTS=${TIMEPOINTS},BANK_P=${BANK_P},BANK_THREADS=${BANK_THREADS},ROUNDS=${ROUNDS},PARTICLES=${PARTICLES},DATA_DIR=${DATA_DIR}"

mkdir -p "${DATA_DIR}"
cat > "${DATA_DIR}/experiment_config.txt" <<EOF
experiment=lv_final_obsdt2_p50
T=${T}
obs_dt=${OBS_DT}
sigma_obs=${SIGMA_OBS}
method_data=${METHOD_DATA}
A_ref=${A_REF}
A_prior=${A_PRIOR}
N_prior=${N_PRIOR}
data_seed=${DATA_SEED}
bank_P=${BANK_P}
bank_threads=${BANK_THREADS}
particles=${PARTICLES}
rounds=${ROUNDS}
A_choices=${A_CHOICES}
methods=${METHODS}
seeds=${SEEDS}
reference_method=${REF_METHOD}
reference_A=${REF_A}
reference_particles=${REF_PARTICLES}
reference_seed=${REF_SEED}
EOF

jid_build=$(sbatch --parsable --job-name=lvf_build --output=logs/lv_final_build_%j.out --error=logs/lv_final_build_%j.err experiments/cluster/build_lotka_volterra_data.sh)
jid_torch=$(sbatch --parsable --job-name=lvf_torch --output=logs/lv_final_torch_%j.out --error=logs/lv_final_torch_%j.err experiments/cluster/build_lotka_volterra_inference.sh)
jid_prep=$(sbatch --parsable --job-name=lvf_prep --output=logs/lv_final_prep_%j.out --error=logs/lv_final_prep_%j.err --dependency=afterok:${jid_build} --export="${export_base},SEED=${DATA_SEED}" experiments/cluster/prepare_lotka_volterra_stability_data.sh)
jid_train=$(sbatch --parsable --job-name=lvf_train --output=logs/lv_final_train_%j.out --error=logs/lv_final_train_%j.err --dependency=afterok:${jid_prep} --export="${export_base},SEED=${BASE_SEED}" experiments/cluster/train_lotka_volterra_summary.sh)

echo "Pipeline submitted:"
echo "  build:        ${jid_build}"
echo "  build_torch:  ${jid_torch}"
echo "  prepare_data: ${jid_prep}"
echo "  train_nn:     ${jid_train}"
echo "  data_dir:     ${DATA_DIR}"
echo "  obs_dt:       ${OBS_DT}"
echo "  A_ref:        ${A_REF}"
echo "  A_prior:      ${A_PRIOR}"
echo "  N_prior:      ${N_PRIOR}"
echo "  bank_P:       ${BANK_P}"
echo "  particles:    ${PARTICLES}"
echo "  rounds:       ${ROUNDS}"
echo "  A_choices:    ${A_CHOICES}"
echo "  methods:      ${METHODS}"
echo "  seeds:        ${SEEDS}"

if [[ "$SUBMIT_REF" == "1" ]]; then
  ref_out_dir="${DATA_DIR}/abc_nn_${REF_METHOD}_refA${REF_A}_P${BANK_P}_p${REF_PARTICLES}"
  jid_ref=$(sbatch --parsable \
    --job-name=lvf_ref \
    --output=logs/lv_final_ref_%j.out \
    --error=logs/lv_final_ref_%j.err \
    --dependency=afterok:${jid_train}:${jid_torch} \
    --time="${REF_TIME_LIMIT}" \
    --export="${export_base},OUT_DIR=${ref_out_dir},SEED=${REF_SEED},METHOD_INFER=${REF_METHOD},A_INFER=${REF_A},PARTICLES=${REF_PARTICLES},ROUNDS=${REF_ROUNDS}" \
    experiments/cluster/run_lotka_volterra_stability_inference.sh)
  echo "  reference:    ${jid_ref} (${REF_METHOD}, A=${REF_A}, particles=${REF_PARTICLES})"
fi

echo "  inference jobs:"
for A_INFER in ${A_CHOICES}; do
  for METHOD_INFER in ${METHODS}; do
    for RUN_SEED in ${SEEDS}; do
      jid_abc=$(sbatch --parsable \
        --job-name=lvf_bank \
        --output=logs/lv_final_bank_%j.out \
        --error=logs/lv_final_bank_%j.err \
        --dependency=afterok:${jid_train}:${jid_torch} \
        --time="${TIME_LIMIT}" \
        --export="${export_base},SEED=${RUN_SEED},A_INFER=${A_INFER},METHOD_INFER=${METHOD_INFER}" \
        experiments/cluster/run_lotka_volterra_stability_inference.sh)
      echo "    ${METHOD_INFER} A=${A_INFER} seed=${RUN_SEED}: ${jid_abc}"
    done
  done
done
