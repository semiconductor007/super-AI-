"""Fixed MASKED_TABLE/CHANNEL_TABLE ABBA on the unchanged public15 runner."""
from collections import Counter
from pathlib import Path
import sys

if not (Path(__file__).parent/"server_table_public_batch.py").is_file():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root/"experiments/20261108_table_module_refinement/runs/public_packet_original_v001/bundle/code"))
    sys.path.insert(0, str(root/"experiments/20261108_channel_event_adaptation/runs/packet_v001/bundle/code"))
import server_table_public_batch as table
import server_channel_batch as channel

read, lines, require, sha, exact, save = table.read, table.lines, table.require, table.sha, table.exact, table.save
previous = table.previous
ARMS = {
    "MASKED_TABLE_A": "participant.table_guard_v001.masked_solution:Solution",
    "CHANNEL_TABLE_A": "participant.table_guard_v001.channel_solution:Solution",
    "CHANNEL_TABLE_B": "participant.table_guard_v001.channel_solution:Solution",
    "MASKED_TABLE_B": "participant.table_guard_v001.masked_solution:Solution",
}
TABLE_SHA = "c117043ca77172536b144d87697687d609a0bbc871ba1d8621140f5ec8cc9a01"
PACKAGE = None


def verify_assets(bundle, *, allow_missing_external=False):
    global PACKAGE
    inventory, plan, index = table._verify_assets(bundle, allow_missing_external=allow_missing_external)
    require(plan["schema"] == "branch_consolidation_public15_abba.v1" and plan["model_runs"] == 4
        and plan["runs_per_arm"] == 1 and plan["GT_read"] is False
        and plan["masked_gap_asset"]["decision_mode"] == table.gap.MODE,
        "Fixed branch ABBA scope differs")
    for arm in ARMS:
        expected = plan["channel_head_assets"] if arm.startswith("CHANNEL_") else plan["head_assets"]["DENSE_UNION"]
        require(plan["head_assets"][arm] == expected, "Parent event weights differ")
    for key in ("masked_gap_asset", "table_asset", "table_metadata_asset"):
        exact(bundle/plan[key]["path"], plan[key]["sha256"])
    require(plan["table_asset"]["sha256"] == TABLE_SHA, "Only the accepted original table checkpoint is frozen here")
    meta = read(bundle/plan["table_metadata_asset"]["path"])
    require(meta == plan["table_metadata"] and meta["weights_sha256"] == TABLE_SHA
        and meta["num_classes"] == 91 and meta["table_label"] == 67, "Table model identity differs")
    require(plan["channel_contract"] == dict(original_p1_capture_preserved=True,
        original_window_support_preserved=True, gap_observation_basis="original",
        additional_visual_forwards=0, nominal_fps_used=False), "Original CHANNEL contract differs")
    prefix = "version/participant/pingpang/participant/weights/"
    for name, digest in plan["channel_head_assets"].items():
        exact(bundle/(prefix+name), digest)
    PACKAGE = bundle/"version/participant/pingpang/participant/table_guard_v001"
    prior = table.module("branch_table_prior", PACKAGE/"prior.py")
    require(prior.Config().__dict__ == plan["table_prior_config"], "Accepted table rule differs")
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    """The existing table receipt contract, parameterized by its actual parent."""
    is_channel = arm.startswith("CHANNEL_")
    parent = "channel_adaptation_v001" if is_channel else "masked_gap_v001"
    info = read(folder/"run_status.json")["solution_info"]["table_guard"]
    require(info["parent"] == parent and info["placement"] == "after_complete_parent_finish_video"
        and info["maximum_forwards_per_video"] == 1 and info["maximum_images_per_video"] == 3
        and info["prior_config"] == plan["table_prior_config"] and info["model"]["metadata"] == plan["table_metadata"]
        and info["model"]["weights_sha256"] == TABLE_SHA, "Executed table contract differs")
    sampling = table.module("branch_table_sampling", PACKAGE/"sampling.py")
    directory = folder/"table_guard_v001"/parent
    require({p.stem for p in directory.glob("*.json")} == set(table.IDS), "Table receipts incomplete")
    predictions, original, stage = lines(folder/"predictions.jsonl"), [], Counter()
    for clip in index["clips"]:
        vid, pts = clip["video_id"], clip["pts_seconds"]
        row = read(directory/(vid+".json"))
        sample, cost, decision = row["sampling"], row["cost"], row["decision"]
        duration = sampling.duration_seconds(pts)
        require(row["schema"] == "table_guard_runtime.v1" and row["video_id"] == vid and row["parent"] == parent
            and row["frame_count"] == len(pts) and abs(row["duration_seconds"]-duration) < 1e-10
            and row["model_weights_sha256"] == TABLE_SHA, "Table video identity differs")
        require(sample["frames_seen"] == len(pts) and sample["mode"] == "existing_native_index"
            and sample["targets_seconds"] == [0., .48, .96] and sample["tie_epsilon_seconds"] == 1e-12
            and sample["extra_rgb_decode"] is False and sample["nominal_fps_used"] is False
            and sample["rgb_cache_peak_bytes"] <= 921600, "Shared sampling contract differs")
        if 0 < duration <= plan["table_prior_config"]["max_video_seconds"]:
            ids = sampling.nearest_frames(pts)
            require(sample["sample_frames"] == ids and sample["sample_pts_seconds"] == [pts[f] for f in ids]
                and sample["resize_calls"] == len(set(ids)) and cost["forward_calls"] == 1
                and cost["image_count"] == 3, "Fixed three-frame batch differs")
        else:
            require(cost["forward_calls"] == cost["image_count"] == 0, "Long clip ran the table model")
        original.extend(dict(video_id=vid, **d["event"]) for d in decision["decisions"])
        selected = [dict(video_id=vid, **d["event"]) for d in decision["decisions"] if d["kept"]]
        require([p for p in predictions if p["video_id"] == vid] == selected
            and decision["selected_events"] == len(selected)
            and decision["baseline_events"] == len(decision["decisions"]), "Final output changed retained event fields")
        stage.update(cost)
        stage.update({"sampling_seconds":sample["sampling_seconds"], "resize_calls":sample["resize_calls"],
                      "table_eof_seconds_before_receipt_write":row["table_eof_seconds_before_receipt_write"]})
    view = table.ParentOutputView(folder, original)
    checked = channel.validate_decisions(view, index, plan, "CHANNEL_A") if is_channel else table.gap.validate_decisions(
        view, index, plan, "MASKED_GAP")
    result = dict(parent=parent, parent_validation=checked, parent_predictions=original,
        table_stage_sums=dict(stage), table_prepare_seconds=info["prepare_seconds"],
        table_receipt_sha256={p.name:sha(p) for p in directory.glob("*.json")})
    if arm == "MASKED_TABLE_B":
        summary = {}
        for name in ARMS:
            state = read(folder.parent/name/"run_status.json")
            process = read(folder.parent/name/"console.process.json")
            current = result if name == arm else read(folder.parent/name/"arm_receipt.json")["decision_validation"]
            summary[name] = dict(inference_fps=state["performance"]["infer_fps"], official_timing=state["timing"],
                process_wall_seconds=process["process_wall_seconds"], resources=process["resource_observed_peaks"],
                table_stage_sums=current["table_stage_sums"], table_prepare_seconds=current["table_prepare_seconds"],
                predictions_sha256=sha(folder.parent/name/"predictions.jsonl"))
        path = folder.parent/"branch_abba_check.json"
        save(path, dict(schema="branch_public_abba_runtime.v1", arms=summary,
            repeated_outputs_equal={name:summary[name+"_A"]["predictions_sha256"] == summary[name+"_B"]["predictions_sha256"]
                                    for name in ("MASKED_TABLE", "CHANNEL_TABLE")},
            scoring_runs=0, scope="Exposed public15 output and real-runtime check; no accuracy or generalization claim"))
        result["abba_check"] = dict(path=path.name, sha256=sha(path))
    return result


previous.ARMS = ARMS
previous.verify_assets = verify_assets
previous.validate_decisions = validate_decisions


if __name__ == "__main__":
    raise SystemExit(previous.main())
