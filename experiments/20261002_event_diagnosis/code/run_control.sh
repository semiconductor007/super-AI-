#!/usr/bin/env bash
set -euo pipefail
EXP=/mnt/storage/experiments/20261002_event_diagnosis
RUN_ROOT="${1:?Usage: bash run_full.sh /absolute/new/run_directory}"
[[ "$RUN_ROOT" = /* ]] || { echo "Absolute run path required"; exit 2; }
[[ ! -e "$RUN_ROOT" ]] || { echo "Run path already exists"; exit 2; }
mkdir -p "$RUN_ROOT"
exec > "$RUN_ROOT/console.log" 2>&1
trap 'rc=$?; echo "$rc" > "$RUN_ROOT/exit_code.txt"; date -Iseconds > "$RUN_ROOT/finished_at.txt"' EXIT
date -Iseconds > "$RUN_ROOT/started_at.txt"
echo "$$" > "$RUN_ROOT/pid.txt"
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage/participant
nvidia-smi -L
python pingpang/integrity.py --verify
python basketball/integrity.py --verify
python pingpang/scripts/check_env.py
python basketball/scripts/check_env.py
unset SOLUTION BLURBALL_BOUNCE_MODE
export PYTHONPATH="$EXP/code"
export BLURBALL_EVAL_CHECKPOINT=/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/checkpoint_5124f9442498.pth
export BLURBALL_EVAL_PROVENANCE=/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/training_provenance.json
export BLURBALL_EVAL_BOUNCE_MODE=robust
python -u /participant/pingpang/run.py --input /participant/pingpang/public_data --output "$RUN_ROOT/outputs" --solution participant.blurball_trained_eval.solution:Solution --decoder gpu
python /mnt/storage/experiments/blurball_20260929/code/scoring/score.py --manifest /participant/pingpang/public_data/manifest.json --gt /participant/pingpang/public_data/gt_public.jsonl --predictions "$RUN_ROOT/outputs/predictions.jsonl" --run-status "$RUN_ROOT/outputs/run_status.json" --output "$RUN_ROOT/outputs/score.json"

