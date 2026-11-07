"""Two fixed public15 arms using the existing official-runner batch machinery."""
from __future__ import annotations

import json
from pathlib import Path
import sys

# In the packet, both frozen helpers are siblings. Local plan preparation uses
# those exact helpers from the already sealed dense public15 packet.
if not (Path(__file__).parent / "server_dense_batch.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        "experiments/20261105_coverage_aware_events/runs/packet_v001/bundle/code"))
import server_dense_batch as previous
from public_heads_batch import IDS, exact, sha

ARMS = {"DENSE_UNION": "participant.dense_context_v001.union_solution:Solution",
        "MASKED_GAP": "participant.masked_gap_v001.solution:Solution"}
MODE = "dense_context_union_masked_gap"
_verify_assets = previous.verify_assets
_validate_decisions = previous.validate_decisions


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = _verify_assets(bundle, allow_missing_external=allow_missing_external)
    if (plan["model_runs"] != 2 or plan["runs_per_arm"] != 1
            or plan["GT_read"] is not False or plan["spatial_models_loaded"] is not False
            or plan["head_assets"]["MASKED_GAP"] != plan["head_assets"]["DENSE_UNION"]
            or plan["masked_gap_asset"]["decision_mode"] != MODE):
        raise ValueError("Fixed gap comparison or base 2D asset relationship differs")
    exact(bundle / plan["masked_gap_asset"]["path"], plan["masked_gap_asset"]["sha256"])
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    # The subclass intentionally preserves the full original parent receipt.
    result = _validate_decisions(folder, index, plan, "DENSE_UNION")
    if arm == "DENSE_UNION":
        return result
    status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    info = status["solution_info"]["masked_gap"]
    if (info["decision_mode"] != MODE or info["model_sha256"] != plan["masked_gap_asset"]["sha256"]
            or info["original_2d_events_preserved"] is not True or info["release"] != "finish_video"
            or info["source_gap_origin"] != "diagnostic_native_pts_gap" or info["nominal_fps_used"]
            or info["extra_rgb_decode"] or info["table_model_loaded"] or info["lifting_model_loaded"]):
        raise ValueError("Masked-gap mode, model identity or preservation contract differs")
    receipts = folder / "masked_gap_v001"
    if {p.name for p in receipts.glob("*.json")} != {vid + ".json" for vid in IDS}:
        raise ValueError("Masked-gap per-video receipts incomplete")
    predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for clip in index["clips"]:
        row = json.loads((receipts / (clip["video_id"] + ".json")).read_text(encoding="utf-8"))
        if (row["schema"] != "masked_gap_runtime.v1" or row["video_id"] != clip["video_id"]
                or row["decision_mode"] != MODE or row["original_2d_events_preserved"] is not True
                or row["old_event_count"] + row["added_event_count"] != row["new_event_count"]
                or row["new_event_count"] != sum(p["video_id"] == clip["video_id"] for p in predictions)
                or row["added_event_count"] != len(row["accepted_ids"])
                or len(row["decisions"]) != len(row["proposals"])
                or row["proposal_counts"]["proposals"] != len(row["proposals"])):
            raise ValueError("Masked-gap proposal, output and receipt counts differ")
    result["masked_gap"] = dict(complete=True, videos=15, receipt_directory="masked_gap_v001",
        receipt_sha256={p.name: sha(p) for p in receipts.glob("*.json")})
    return result


# Reuse preflight, immutable asset checks, GPU runner, timeout/resource sampling,
# and output validation. Only arm definitions and extra decision receipts change.
previous.ARMS = ARMS
previous.verify_assets = verify_assets
previous.validate_decisions = validate_decisions


if __name__ == "__main__":
    raise SystemExit(previous.main())
