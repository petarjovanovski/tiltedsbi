#!/bin/bash
# Submit the tilted and forward bank ABC-SMC runs reported in the paper:
# tilted seeds 71-75 for all three models; forward seeds LV 60-64,
# repressilator 53-57, NF-kB 61-65.
set -euo pipefail

PROJECT="${PROJECT:-$HOME/CASRProject}"
cd "$PROJECT"
mkdir -p logs

submit() {
  local script="$1" kind="$2" seed="$3"
  sbatch --parsable --export=ALL,RUN_KIND="$kind",SEED="$seed" \
    "experiments/cluster/${script}"
}

for seed in 71 72 73 74 75; do
  echo "lv tilted ${seed}: $(submit run_lotka_volterra_tilting_comparison.sh tilted "$seed")"
  echo "rep tilted ${seed}: $(submit run_repressilator_tilting_comparison.sh tilted "$seed")"
  echo "nfkb tilted ${seed}: $(submit run_nfkb_tilting_comparison.sh tilted "$seed")"
done
for seed in 60 61 62 63 64; do
  echo "lv forward ${seed}: $(submit run_lotka_volterra_tilting_comparison.sh forward "$seed")"
done
for seed in 53 54 55 56 57; do
  echo "rep forward ${seed}: $(submit run_repressilator_tilting_comparison.sh forward "$seed")"
done
for seed in 61 62 63 64 65; do
  echo "nfkb forward ${seed}: $(submit run_nfkb_tilting_comparison.sh forward "$seed")"
done
