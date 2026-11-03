#!/usr/bin/env bash
# Independent public15 batch. Never changes shared/default participant sources.
set -euo pipefail
BASE="$(realpath "$1")"
OUT="$BASE/runs/public15_v001"
PREFLIGHT="$OUT.preflight"
ENGINE='/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache'
test "$BASE" = '/mnt/storage/experiments/20261103_public15_baseline/server_batches/public15_v001'
test ! -e "$OUT"
test ! -e "$PREFLIGHT"
mkdir "$PREFLIGHT"
trap 'rc=$?; printf "%s\n" "$rc" > "$PREFLIGHT/exit_code.txt"; date -u +%FT%TZ > "$PREFLIGHT/finished_at.txt"' EXIT
printf '%s\n' "$$" > "$PREFLIGHT/pid.txt"
date -u +%FT%TZ > "$PREFLIGHT/started_at.txt"
source /mnt/storage/competition_setup/env.sh
unset SOLUTION DECODER PINGPANG_BALL_ONNX PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PINGPANG_BACKEND=tensorrt
cd /mnt/storage
if test -f AGENTS.md; then sha256sum AGENTS.md > "$PREFLIGHT/global_AGENTS.sha256"; else printf 'global AGENTS.md absent; preserved; current snapshot is rules/AGENTS.md\n' > "$PREFLIGHT/global_AGENTS_missing.txt"; fi
sha256sum "$BASE/rules/AGENTS.md" STATUS.md > "$PREFLIGHT/rules_and_status.sha256"
nvidia-smi -L > "$PREFLIGHT/gpu_list.txt"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$PREFLIGHT/gpu_tasks.txt"
test ! -s "$PREFLIGHT/gpu_tasks.txt"
python -B "$BASE/code/check_payload.py" "$BASE" > "$PREFLIGHT/payload_check.json"
# The runner separately checks the isolated runtime; do not duplicate those here.
cd /mnt/storage/participant
for TASK in pingpang basketball; do
  python -B "$TASK/integrity.py" --verify > "$PREFLIGHT/shared_${TASK}_integrity.log" 2>&1
  python -B "$TASK/scripts/check_env.py" > "$PREFLIGHT/shared_${TASK}_environment.log" 2>&1
done
cd "$BASE"
# Finite outer limit; inner runner has two per-arm timeouts and preserves failure.
timeout --signal=TERM --kill-after=30s 1500s python -B "$BASE/code/public15_server_batch.py" \
  --bundle-root "$BASE" --output "$OUT" --engine-cache "$ENGINE" --timeout-sec 300 --execute
python -B "$BASE/code/check_payload.py" "$BASE" > "$PREFLIGHT/payload_after.json"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$PREFLIGHT/gpu_tasks_after.txt"
