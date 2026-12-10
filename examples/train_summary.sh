#!/usr/bin/env bash
# Usage: bash examples/train_summary.sh X.bin THETA.bin OUTPUT_DIR [training options]
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo "Usage: $0 X.bin THETA.bin OUTPUT_DIR [training options]" >&2
  exit 2
fi
project=$(cd "$(dirname "$0")/.." && pwd)
x_bin=$1
theta_bin=$2
output_dir=$3
shift 3
exec "${PYTHON:-python3}" "$project/scripts/training/train_summary_network.py" \
  --x-bin "$x_bin" --theta-bin "$theta_bin" --out-dir "$output_dir" "$@"
