#!/usr/bin/env bash
set -uo pipefail
source /mnt/storage/competition_setup/env.sh
EXP=/mnt/storage/experiments/20261002_contact_geometry
PY=/opt/conda/envs/conda_env/bin/python3
if [ -e "$EXP/runs/baseline_control/outputs/run_status.json" ] || [ -e "$EXP/runs/full_candidate/outputs/pingpang/run_status.json" ]; then
    echo "Refusing to overwrite this completed experiment. Use official run_all.sh with a new output directory."
    exit 64
fi
printf '%s\n' "$$" > "$EXP/logs/full.pid.txt"
mkdir -p "$EXP/runs/baseline_control/outputs" "$EXP/runs/full_candidate/outputs"
rc=0
PYTHONPATH=/participant/pingpang "$PY" "$EXP/code/check_structural_cases.py" > "$EXP/logs/structural_checks.log" 2>&1 || rc=$?
if [ "$rc" -eq 0 ]; then
    TABLE_CONTACT_MODE=baseline PYTHONPATH=/participant/pingpang "$PY" /participant/pingpang/run.py --input /participant/input/pingpang --output "$EXP/runs/baseline_control/outputs" --solution participant.table_contact_v2.solution:Solution --decoder gpu --timeout-sec 7200 > "$EXP/logs/baseline_full.log" 2>&1 || rc=$?
fi
if [ "$rc" -eq 0 ]; then
    SOLUTION=participant.table_contact_v2.solution:Solution TABLE_CONTACT_MODE=independent_wrists bash /participant/run_all.sh /participant/input "$EXP/runs/full_candidate/outputs" > "$EXP/logs/candidate_joint.log" 2>&1 || rc=$?
fi
printf '%s\n' "$rc" > "$EXP/logs/full.exit_code.txt"
exit "$rc"
