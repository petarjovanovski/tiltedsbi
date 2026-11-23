#!/usr/bin/env bash
# Usage: bash examples/infer.sh lv|rep|nfkb|hh forward|tilted [driver options]
# Pass --data-dir, --calibration, --out-dir and your inference settings explicitly.
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 lv|rep|nfkb|hh forward|tilted [driver options]" >&2
  exit 2
fi
project=$(cd "$(dirname "$0")/.." && pwd)
model=$1
mode=$2
shift 2
case "$model" in
  lv) driver=lv_guided_abc_smc ;;
  rep) driver=rep_guided_abc_smc ;;
  nfkb) driver=nfkb_guided_abc_smc ;;
  hh) driver=hh_guided_abc_smc ;;
  *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
executable="${BUILD_DIR:-$project/build-torch}/$driver"
case "$mode" in
  forward) exec "$executable" "$@" ;;
  tilted)
    if [[ "$model" == hh ]]; then
      echo "The HH paper experiment uses forward ABC-SMC with hand-written summaries." >&2
      exit 2
    fi
    exec "$executable" --parameter-guidance --threshold-rule rho-weighted-accepted-mean "$@"
    ;;
  *) echo "Choose forward or tilted" >&2; exit 2 ;;
esac
