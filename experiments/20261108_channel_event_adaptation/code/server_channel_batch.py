"""Public15 MASKED/CHANNEL ABBA using the frozen official-runner machinery."""
from pathlib import Path
import json
import sys

if not (Path(__file__).parent / "server_gap_batch.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/code"))
import server_gap_batch as gap
from public_heads_batch import IDS, exact, sha

previous = gap.previous
ARMS = {
    "MASKED_A": "participant.masked_gap_v001.solution:Solution",
    "CHANNEL_A": "participant.channel_adaptation_v001.solution:Solution",
    "CHANNEL_B": "participant.channel_adaptation_v001.solution:Solution",
    "MASKED_B": "participant.masked_gap_v001.solution:Solution",
}
_verify_assets = gap._verify_assets


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = _verify_assets(bundle, allow_missing_external=allow_missing_external)
    if (plan["schema"] != "channel_adaptation_public15_abba.v1"
            or plan["model_runs"] != 4 or plan["runs_per_arm"] != 1
            or plan["GT_read"] is not False or plan["spatial_models_loaded"] is not False
            or plan["masked_gap_asset"]["decision_mode"] != gap.MODE
            or any(plan["head_assets"][arm] != plan["head_assets"]["DENSE_UNION"]
                   for arm in ("MASKED_A", "MASKED_B", "MASKED_GAP"))
            or any(plan["head_assets"][arm] != plan["channel_head_assets"]
                   for arm in ("CHANNEL_A", "CHANNEL_B"))
            or plan["channel_contract"] != dict(original_p1_capture_preserved=True,
                original_window_support_preserved=True, gap_observation_basis="original",
                additional_visual_forwards=0, nominal_fps_used=False)):
        raise ValueError("Fixed channel ABBA scope or asset relationship differs")
    exact(bundle / plan["masked_gap_asset"]["path"], plan["masked_gap_asset"]["sha256"])
    prefix = "version/participant/pingpang/participant/weights/"
    for name, digest in plan["channel_head_assets"].items():
        exact(bundle / (prefix + name), digest)
    if set(plan["channel_head_assets"]) != {
        "channel_adaptation_v001/dense/model.pt", "channel_adaptation_v001/dense/normalization.json",
        "channel_adaptation_v001/window/model.pt", "channel_adaptation_v001/window/normalization.json"}:
        raise ValueError("Expected exactly the two adapted event heads and normalizers")
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    if arm.startswith("MASKED_"):
        # Aliases must reach the actual MASKED validator; its inherited dense
        # receipt deliberately uses the DENSE_UNION plan asset key.
        return gap.validate_decisions(folder, index, plan, "MASKED_GAP")
    status = read(folder / "run_status.json")
    info = status["solution_info"]["channel_adaptation"]
    expected = dict(version="v001", release="finish_video", final_native_frame_excluded=True,
                    table_model_loaded=False, lifting_model_loaded=False, **plan["channel_contract"])
    if any(info.get(key) != value for key, value in expected.items()) or info["head_assets"] != plan["channel_head_assets"]:
        raise ValueError("Executed channel contract or adapted weights differ")
    receipts = folder / "channel_adaptation_v001"
    if {p.name for p in receipts.glob("*.json")} != {vid + ".json" for vid in IDS}:
        raise ValueError("Channel per-video receipts incomplete")
    predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for clip in index["clips"]:
        row = read(receipts / (clip["video_id"] + ".json"))
        support, replacement, clock = row["original_support"], row["replacement"], row["native_clock"]
        if (row["video_id"] != clip["video_id"] or row["frame_count"] != clip["frame_count"]
                or row["original_observations"] != clip["frame_count"]
                or row["selected_events"] != sum(p["video_id"] == clip["video_id"] for p in predictions)
                or clock["fps_estimation_used"] is not False or clock["native_pts_count"] != clip["frame_count"]
                or support["view"] != "augmented" or support["original_support_preserved"] is not True
                or support["gap_observation_basis"] != "original" or support["gt_used"] is not False
                or support["candidates"] != row["full_candidates"]
                or support["original_candidates"] + len(support["added_candidate_frames"]) != row["full_candidates"]
                or replacement["video_id"] != clip["video_id"]
                or replacement["replaced"] != len(replacement["changes"])
                or replacement["added_observation_rows"] != 0
                or replacement["final_native_frame_excluded"] is not True
                or row["gap_events_added"] > row["selected_events"]):
            raise ValueError("Channel native clock, original support, or output counts differ")
    return dict(complete=True, videos=15, predictions=len(predictions),
                receipt_directory="channel_adaptation_v001",
                receipt_sha256={p.name:sha(p) for p in receipts.glob("*.json")})


previous.ARMS = ARMS
previous.verify_assets = verify_assets
previous.validate_decisions = validate_decisions


if __name__ == "__main__":
    raise SystemExit(previous.main())
