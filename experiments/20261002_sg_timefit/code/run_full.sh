#!/usr/bin/env bash
set -uo pipefail
source /mnt/storage/competition_setup/env.sh
EXP=/mnt/storage/experiments/20261002_sg_timefit
PY=/opt/conda/envs/conda_env/bin/python3
if [ -e "$EXP/runs/full_control/outputs/run_status.json" ] || [ -e "$EXP/runs/full_lazy/outputs/pingpang/run_status.json" ]; then
    echo 'Refusing to overwrite existing full results'; exit 64
fi
rc=0
for task in pingpang basketball; do
    "$PY" "/participant/$task/integrity.py" --verify || rc=$?
    "$PY" "/participant/$task/scripts/check_env.py" || rc=$?
done
if [ "$rc" -eq 0 ]; then
    mkdir -p "$EXP/runs/full_control/outputs"
    TABLE_CONTACT_MODE=independent_wrists PYTHONPATH=/participant/pingpang "$PY" /participant/pingpang/run.py --input /participant/input/pingpang --output "$EXP/runs/full_control/outputs" --solution participant.table_contact_v2.solution:Solution --decoder gpu --timeout-sec 7200 > "$EXP/logs/full_control.log" 2>&1 || rc=$?
fi
if [ "$rc" -eq 0 ]; then
    mkdir -p "$EXP/runs/full_lazy/outputs/basketball"
    # Same TRT version/GPU/ONNX hash; reuse existing reference cache only.
    cp -a /mnt/storage/experiments/20261002_contact_geometry/runs/full_candidate/outputs/basketball/trt_cache "$EXP/runs/full_lazy/outputs/basketball/"
    SOLUTION=participant.contact_lazy_v3.solution:Solution TABLE_CONTACT_MODE=independent_wrists bash /participant/run_all.sh /participant/input "$EXP/runs/full_lazy/outputs" > "$EXP/logs/full_lazy_joint.log" 2>&1 || rc=$?
fi
printf '%s\n' "$rc" > "$EXP/logs/full.exit_code.txt"
exit "$rc"
