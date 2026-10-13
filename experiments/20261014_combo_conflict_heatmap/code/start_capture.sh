#!/usr/bin/env bash
set -euo pipefail
workspace="${1:?workspace required}"
run_id="${2:?run id required}"
source "$workspace/competition_setup/env.sh"
cd "$workspace"
unset SOLUTION
unset PYTHONPATH
python "$workspace/experiments/20261014_combo_conflict_heatmap/code/run_server_capture.py" \
  --workspace "$workspace" --run-id "$run_id"
