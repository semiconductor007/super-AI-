"""One MASKED/table ABBA using the existing public15 runner and resource sampler."""
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import sys

if not (Path(__file__).parent/"server_gap_batch.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]/
        "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/code"))
import server_gap_batch as gap
from public_heads_batch import IDS, exact, sha, save

previous = gap.previous
ARMS = {
    "MASKED_A": "participant.masked_gap_v001.solution:Solution",
    "TABLE_A": "participant.table_guard_v001.masked_solution:Solution",
    "TABLE_B": "participant.table_guard_v001.masked_solution:Solution",
    "MASKED_B": "participant.masked_gap_v001.solution:Solution",
}
_verify_assets = gap._verify_assets


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def require(value, message):
    if not value:
        raise ValueError(message)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = _verify_assets(bundle, allow_missing_external=allow_missing_external)
    require(plan["schema"] == "table_guard_public15_abba.v1" and plan["model_runs"] == 4
        and plan["runs_per_arm"] == 1 and plan["GT_read"] is False
        and plan["masked_gap_asset"]["decision_mode"] == gap.MODE
        and all(plan["head_assets"][arm] == plan["head_assets"]["DENSE_UNION"] for arm in ARMS),
        "Fixed table ABBA scope or parent assets differ")
    for key in ("masked_gap_asset", "table_asset", "table_metadata_asset"):
        exact(bundle/plan[key]["path"], plan[key]["sha256"])
    meta = read(bundle/plan["table_metadata_asset"]["path"])
    require(meta == plan["table_metadata"] and meta["schema"] == "table_guard_model.v1"
        and meta["architecture"] == "ssdlite320_mobilenet_v3_large" and meta["input_size"] == 320
        and meta["num_classes"] == 91 and meta["table_label"] == 67
        and meta["weights_sha256"] == plan["table_asset"]["sha256"], "Fixed table metadata differs")
    package = bundle/"version/participant/pingpang/participant/table_guard_v001"
    prior = module("public_table_frozen_prior", package/"prior.py")
    require(prior.Config().__dict__ == plan["table_prior_config"], "Original spatial rule changed")
    return inventory, plan, index


class ParentOutputView:
    """Read-only parent validation view; no original output file is changed."""
    def __init__(self, folder, rows):
        self.folder, self.rows = folder, rows

    def __truediv__(self, name):
        return self if name == "predictions.jsonl" else self.folder/name

    def read_text(self, **unused):
        return "\n".join(json.dumps(row, allow_nan=False) for row in self.rows)


def check_table(folder, index, plan):
    status = read(folder/"run_status.json")
    info = status["solution_info"]["table_guard"]
    require(info["parent"] == "masked_gap_v001"
        and info["placement"] == "after_complete_parent_finish_video"
        and info["maximum_forwards_per_video"] == 1 and info["maximum_images_per_video"] == 3
        and info["prior_config"] == plan["table_prior_config"]
        and info["model"]["metadata"] == plan["table_metadata"]
        and info["model"]["weights_sha256"] == plan["table_asset"]["sha256"], "Executed table model or placement differs")
    # The parent validator is given the original events saved by the table
    # post-gate, so its pre-filter output counts retain their original meaning.
    package = Path(__file__).resolve().parents[1]/"version/participant/pingpang/participant/table_guard_v001"
    prior = module("public_table_checked_prior", package/"prior.py")
    sampling = module("public_table_checked_sampling", package/"sampling.py")
    config = prior.Config()
    directory = folder/"table_guard_v001/masked_gap_v001"
    require({p.stem for p in directory.glob("*.json")} == set(IDS), "Table receipts incomplete")
    predictions = lines(folder/"predictions.jsonl")
    parent_rows, stage = [], Counter()
    for clip in index["clips"]:
        vid, pts = clip["video_id"], clip["pts_seconds"]
        row = read(directory/(vid+".json"))
        sample, cost, decision = row["sampling"], row["cost"], row["decision"]
        duration = sampling.duration_seconds(pts)
        require(row["schema"] == "table_guard_runtime.v1" and row["video_id"] == vid
            and row["parent"] == "masked_gap_v001" and row["frame_count"] == len(pts)
            and abs(row["duration_seconds"]-duration) < 1e-10
            and row["model_weights_sha256"] == plan["table_asset"]["sha256"], "Table video identity differs")
        require(sample["frames_seen"] == len(pts) and sample["targets_seconds"] == [0., .48, .96]
            and sample["tie_epsilon_seconds"] == 1e-12 and sample["tie_rule"] == "earlier native frame"
            and sample["mode"] == "existing_native_index" and sample["extra_rgb_decode"] is False
            and sample["nominal_fps_used"] is False and sample["rgb_cache_peak_bytes"] <= 921600,
            "Table sampling contract differs")
        if 0 < duration <= config.max_video_seconds:
            ids = sampling.nearest_frames(pts)
            require(sample["sample_frames"] == ids and sample["sample_pts_seconds"] == [pts[f] for f in ids]
                and sample["resize_calls"] == len(set(ids)) and cost["forward_calls"] == 1
                and cost["image_count"] == 3, "Three native RGB samples or batch count differ")
        else:
            require(cost["forward_calls"] == cost["image_count"] == 0, "Out-of-scope video ran table inference")
        original = [d["event"] for d in decision["decisions"]]
        parent_rows.extend(dict(video_id=vid, **e) for e in original)
        built = prior.build_prior(decision["prior"]["observations"], clip["width"], clip["height"],
                                  len(pts)/duration if duration else 0., len(pts), config)
        selected, expected = prior.select(original, built, config)
        require(decision == expected, "Saved table decision differs from the unchanged post-gate")
        require([p for p in predictions if p["video_id"] == vid] == [dict(video_id=vid, **e) for e in selected],
                "Final output differs from unchanged retained parent events")
        for key, value in cost.items():
            require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, "Invalid table stage cost")
            stage[key] += value
        stage["sampling_seconds"] += sample["sampling_seconds"]
        stage["resize_calls"] += sample["resize_calls"]
        stage["table_eof_seconds_before_receipt_write"] += row["table_eof_seconds_before_receipt_write"]
    result = gap.validate_decisions(ParentOutputView(folder, parent_rows), index, plan, "MASKED_GAP")
    return dict(parent_validation=result, parent_predictions=parent_rows,
        table_stage_sums=dict(stage), table_prepare_seconds=info["prepare_seconds"],
        table_receipt_sha256={p.name:sha(p) for p in directory.glob("*.json")})


def abba_summary(root):
    results = {}
    outputs = {arm: lines(root/arm/"predictions.jsonl") for arm in ARMS}
    for arm in ARMS:
        status, process = read(root/arm/"run_status.json"), read(root/arm/"console.process.json")
        result = dict(predictions_sha256=sha(root/arm/"predictions.jsonl"), predictions=len(outputs[arm]),
            official_timing=status["timing"], inference_fps=status["performance"]["infer_fps"],
            process_wall_seconds=process["process_wall_seconds"], resources=process["resource_observed_peaks"])
        if arm.startswith("TABLE_"):
            result["table_stages"] = read(root/arm/"arm_receipt.json")["decision_validation"]["table_stage_sums"]
        results[arm] = result
    report = dict(schema="table_public_abba_runtime_check.v1", arms=results,
        repeat_predictions_byte_equal={name:sha(root/(name+"_A")/"predictions.jsonl") ==
            sha(root/(name+"_B")/"predictions.jsonl") for name in ("MASKED", "TABLE")},
        parent_output_identity={repeat:read(root/("TABLE_"+repeat)/"arm_receipt.json")
            ["decision_validation"]["parent_predictions"] == outputs["MASKED_"+repeat] for repeat in ("A", "B")},
        scope="Exposed public15 ABBA runtime/output check only; no event scoring or hidden/generalization claim",
        resources="One-second process-tree RSS and device-wide GPU samples; not exact allocation peaks",
        costs="Official inference FPS is primary; nested table timers are diagnostic and must not be summed as independent wall time")
    path = root/"table_abba_check.json"
    save(path, report)
    return dict(path=path.name, sha256=sha(path))


def validate_decisions(folder, index, plan, arm):
    result = check_table(folder, index, plan) if arm.startswith("TABLE_") else gap.validate_decisions(
        folder, index, plan, "MASKED_GAP")
    if arm == "MASKED_B":
        result["abba_check"] = abba_summary(folder.parent)
    return result


previous.ARMS = ARMS
previous.verify_assets = verify_assets
previous.validate_decisions = validate_decisions


if __name__ == "__main__":
    raise SystemExit(previous.main())
