#!/usr/bin/env bash
# Run only after user starts the server and server AGENTS/STATUS/tasks are read.
set -euo pipefail
BASE="$(realpath "$1")"
NATIVE="$(realpath "$2")"
OUT="$3"
case "$BASE" in /mnt/storage/experiments/20261103_pose_evidence_probe/server_batches/*) ;; *) exit 2;; esac
case "$OUT" in "$BASE"/runs/*) ;; *) exit 2;; esac
test ! -e "$OUT"
PREFLIGHT="$OUT.preflight"
test ! -e "$PREFLIGHT"
mkdir -p "$PREFLIGHT"
trap 'rc=$?; printf "%s\n" "$rc" > "$PREFLIGHT/exit_code.txt"; date -u +%FT%TZ > "$PREFLIGHT/finished_at.txt"' EXIT
printf '%s\n' "$$" > "$PREFLIGHT/pid.txt"
date -u +%FT%TZ > "$PREFLIGHT/started_at.txt"
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage
sha256sum "$BASE/rules/AGENTS.md" STATUS.md > "$PREFLIGHT/server_documents.sha256"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$PREFLIGHT/gpu_tasks.txt"
test ! -s "$PREFLIGHT/gpu_tasks.txt"
python -B "$BASE/code/check_payload.py" "$BASE" > "$PREFLIGHT/payload_check.json"
cd /mnt/storage/participant
nvidia-smi -L > "$PREFLIGHT/gpu_list.txt"
python pingpang/integrity.py --verify > "$PREFLIGHT/pingpang_integrity.log" 2>&1
python basketball/integrity.py --verify > "$PREFLIGHT/basketball_integrity.log" 2>&1
python pingpang/scripts/check_env.py > "$PREFLIGHT/pingpang_environment.log" 2>&1
python basketball/scripts/check_env.py > "$PREFLIGHT/basketball_environment.log" 2>&1
python -B -c 'import json, torch, torchvision; from torchvision.extension import _has_ops; assert torch.__version__.split("+")[0] == "2.1.2", "Fixed torch version mismatch"; assert torchvision.__version__.split("+")[0] == "0.16.2", "Audited torchvision version mismatch"; assert _has_ops(), "torchvision compiled ops unavailable"; print(json.dumps({"torch":torch.__version__, "torchvision":torchvision.__version__, "compiled_ops":True}))' > "$PREFLIGHT/torchvision.json" 2>&1
python -B "$BASE/code/pose_probe.py" \
  --manifest "$BASE/data/inputs_v001.json" \
  --manifest-sha256 68caa3269537b5f8e12cdd69fc4b254735b5538054e0b7ef53a142f1997145d4 \
  --weights "$BASE/weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth" \
  --weights-sha256 fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926 \
  --native-root "$NATIVE" --output "$OUT" --device cuda:0
