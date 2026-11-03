"""Summarize sealed, label-free pose evidence without thresholds or scoring.

Reads only inputs_v001.json and five named probe artifacts. No media, labels,
models, datasets, network, visual sample selection, training, or inference.
Person/keypoint scores and every returned person's two wrists are retained in
descriptive statistics. A completed 921-candidate run is required.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

EXP = Path(__file__).resolve().parents[1]
MANIFEST_SHA256 = "68caa3269537b5f8e12cdd69fc4b254735b5538054e0b7ef53a142f1997145d4"
PROBE_SHA256 = "3d3a2d029ae10e17ab0966eab1500211a6205b4ddc6a680c859e0aa3797451f7"
WEIGHTS_SHA256 = "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"
KEYPOINT_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
                  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle")
WRIST_INDICES = (9, 10)
# This is a floating-point identity check, not an event/score/distance threshold.
NUMERIC_EPSILON = 1e-9
CID_RE = re.compile(rb'"candidate_id"\s*:\s*"([^"\\]+)"')
VID_RE = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, rel_tol=NUMERIC_EPSILON, abs_tol=NUMERIC_EPSILON)


def distribution(values):
    """Linear-interpolated descriptive quantiles, not decision cutoffs."""
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "min": None, "p05": None, "p25": None, "median": None,
                "p75": None, "p95": None, "max": None, "mean": None, "std_population": None}
    require(all(finite(value) for value in ordered), "nonfinite descriptive value")
    def quantile(fraction):
        position = (len(ordered)-1) * fraction
        lo = math.floor(position)
        hi = min(lo+1, len(ordered)-1)
        return ordered[lo] + (ordered[hi]-ordered[lo])*(position-lo)
    mean = math.fsum(ordered)/len(ordered)
    variance = math.fsum((value-mean)**2 for value in ordered)/len(ordered)
    return {"count": len(ordered), "min": ordered[0], "p05": quantile(.05), "p25": quantile(.25),
            "median": quantile(.5), "p75": quantile(.75), "p95": quantile(.95), "max": ordered[-1],
            "mean": mean, "std_population": math.sqrt(variance)}


def validate_manifest(manifest):
    allowed, protected = manifest["allowed_video_ids"], manifest["protected_video_ids"]
    require(len(allowed) == len(set(allowed)) == 121, "allowed121 ID set")
    require(len(protected) == len(set(protected)) == 33 and not set(allowed) & set(protected), "protected ID-only exclusion set")
    videos = {row["video_id"]: row for row in manifest["videos"]}
    require(len(videos) == len(manifest["videos"]) == 121 and set(videos) == set(allowed), "manifest video set")
    for vid, row in videos.items():
        times = row["pts_seconds"]
        require(integer(row["frame_count"], 1) and len(times) == row["frame_count"], "manifest frame count")
        require(all(finite(t) for t in times) and all(a < b for a,b in zip(times,times[1:])), "manifest native PTS")
        require(integer(row["width"], 1) and integer(row["height"], 1), "manifest dimensions")
    candidates = {}
    for row in manifest["candidates"]:
        cid, vid, frame = row["candidate_id"], row["video_id"], row["native_frame_id"]
        require(vid in videos and vid not in protected and cid not in candidates, "candidate scope/uniqueness")
        require(integer(frame) and frame < videos[vid]["frame_count"] and cid == f"{vid}:{frame}", "candidate native identity")
        require(row["raw_ball_input_frame_id"] == frame+1, "ball middle-frame mapping exactly once")
        require(row["pts_seconds"] == videos[vid]["pts_seconds"][frame], "manifest candidate PTS identity")
        for field in ("camera_family", "width", "height", "media_path", "media_sha256"):
            require(row[field] == videos[vid][field], f"candidate/video {field}")
        require(all(finite(row["ball"][k]) for k in ("x", "y", "conf")), "manifest ball fields")
        require(re.fullmatch(r"[0-9a-f]{64}", row["rgb_sha256"]) is not None, "manifest RGB SHA")
        candidates[cid] = row
    require(manifest["candidate_count"] == len(candidates) == 921, "fixed921 centers")
    smoke, remaining = manifest["smoke_candidate_ids"], manifest["remaining_candidate_ids"]
    require(len(smoke) == 10 and len(remaining) == 911 and len(set(smoke+remaining)) == 921
            and set(smoke+remaining) == set(candidates), "smoke10+remaining911 partition")
    families = sorted({r["camera_family"] for r in candidates.values()})
    require(len(families) == 10, "fixed ten families")
    expected_smoke = [min((r for r in candidates.values() if r["camera_family"] == family),
                         key=lambda r:(hashlib.sha256(r["candidate_id"].encode("utf-8")).hexdigest(),r["candidate_id"]))["candidate_id"]
                      for family in families]
    require(smoke == expected_smoke, "smoke selection must remain ID-hash based")
    return videos, candidates, families


def phase_execution_order(manifest, candidates):
    """Mirror only decode/invocation ordering, never pose selection."""
    order = []
    decoded_frames = 0
    videos = {v["video_id"]:v for v in manifest["videos"]}
    for phase, field in (("smoke","smoke_candidate_ids"),("remaining","remaining_candidate_ids")):
        by_video = OrderedDict()
        for cid in manifest[field]:
            by_video.setdefault(candidates[cid]["video_id"],[]).append(cid)
        for vid, ids in by_video.items():
            decoded_frames += videos[vid]["frame_count"]
            order.extend((cid,phase) for cid in sorted(ids,key=lambda item:candidates[item]["native_frame_id"]))
    return order, decoded_frames


def jsonl_rows(path, candidates, require_video_id):
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            ids = CID_RE.findall(raw)
            require(len(ids) == 1, f"{path.name}:{line_number}: unique candidate ID absent")
            cid = ids[0].decode("ascii")
            require(cid in candidates, f"{path.name}:{line_number}: unplanned/protected candidate refused before payload parse")
            if require_video_id:
                vids = VID_RE.findall(raw)
                require(len(vids) == 1 and vids[0].decode("ascii") == candidates[cid]["video_id"], "output video rejected before payload parse")
            row = json.loads(raw)
            require(row["candidate_id"] == cid, "JSONL candidate identity changed")
            yield row


def validate_raw(raw, person_count, tensor_shapes):
    require(integer(person_count), "person_count must be a nonnegative count")
    shapes = {"boxes":[person_count,4], "labels":[person_count], "scores":[person_count],
              "keypoints":[person_count,17,3], "keypoints_scores":[person_count,17]}
    require(isinstance(raw,dict) and all(k in raw for k in shapes), "raw pose fields missing")
    require(isinstance(tensor_shapes,dict), "actual tensor shapes required")
    for key, expected_shape in shapes.items():
        require(isinstance(raw[key],list) and len(raw[key]) == person_count, "raw person cardinality")
        require(tensor_shapes.get(key) == expected_shape, f"raw shape identity: {key}")
    for person in range(person_count):
        require(len(raw["boxes"][person]) == 4 and all(finite(v) for v in raw["boxes"][person]), "box format")
        require(integer(raw["labels"][person]) and finite(raw["scores"][person]), "person raw class/score format")
        require(len(raw["keypoints"][person]) == len(raw["keypoints_scores"][person]) == 17, "COCO17 shape")
        for point, score in zip(raw["keypoints"][person],raw["keypoints_scores"][person]):
            require(isinstance(point,list) and len(point) == 3 and all(finite(v) for v in point) and finite(score), "raw keypoint format")


class Group:
    def __init__(self):
        self.candidate_count = 0
        self.person_counts = Counter()
        self.model_classes = Counter()
        self.person_scores = []
        self.keypoint_scores = []
        self.joint_scores = [[] for _ in KEYPOINT_NAMES]
        self.keypoint_v = []
        self.wrist_scores = []
        self.all_wrist_distances = []
        self.nearest_wrist_distances = []
        self.model_seconds = []

    def add(self, row):
        self.candidate_count += 1
        count, raw = row["person_count"], row["raw"]
        self.person_counts[count] += 1
        self.model_classes.update(raw["labels"])
        self.person_scores.extend(raw["scores"])
        self.model_seconds.append(row["model_call_seconds"])
        distances = []
        for points, scores in zip(raw["keypoints"],raw["keypoints_scores"]):
            self.keypoint_scores.extend(scores)
            for joint,(point,score) in enumerate(zip(points,scores)):
                self.joint_scores[joint].append(score)
                self.keypoint_v.append(point[2])
            for joint in WRIST_INDICES:
                dx = (points[joint][0]-row["ball"]["x"])/row["width"]
                dy = (points[joint][1]-row["ball"]["y"])/row["height"]
                distance = math.hypot(dx,dy)
                require(finite(distance), "nonfinite normalized wrist distance arithmetic")
                distances.append(distance)
                self.wrist_scores.append(scores[joint])
        self.all_wrist_distances.extend(distances)
        if distances:
            self.nearest_wrist_distances.append(min(distances))

    def summary(self):
        return {"candidates":self.candidate_count,
            "zero_returned_person_candidates":self.person_counts.get(0,0),
            "returned_person_total":sum(n*count for n,count in self.person_counts.items()),
            "person_count_frequency":{str(k):v for k,v in sorted(self.person_counts.items())},
            "model_person_class_id_frequency":{str(k):v for k,v in sorted(self.model_classes.items())},
            "person_scores_raw":distribution(self.person_scores),
            "keypoint_scores_raw_all17":distribution(self.keypoint_scores),
            "keypoint_scores_raw_by_joint":{name:distribution(self.joint_scores[i]) for i,name in enumerate(KEYPOINT_NAMES)},
            "keypoint_v_raw_not_visibility":distribution(self.keypoint_v),
            "wrist_scores_raw_both_wrists_all_persons":distribution(self.wrist_scores),
            "wrist_distance_normalized_all_persons_both_wrists":distribution(self.all_wrist_distances),
            "nearest_wrist_distance_normalized_per_candidate":distribution(self.nearest_wrist_distances),
            "nearest_distance_absent_because_no_person":self.person_counts.get(0,0),
            "synchronized_model_call_seconds_per_candidate":distribution(self.model_seconds)}


def summarize(args):
    output = args.output.resolve()
    require(not output.exists(), "refuse to overwrite an existing summary")
    manifest_path = args.manifest.resolve()
    require(sha(manifest_path) == args.manifest_sha256, "manifest SHA mismatch")
    manifest = load(manifest_path)
    videos,candidates,families = validate_manifest(manifest)
    expected_order,phase_decoded_frames = phase_execution_order(manifest,candidates)
    names = ("pose_outputs.jsonl","run_status.json","model_receipt.json","input_precheck.json","invocations.jsonl")
    paths = {name:args.run_dir.resolve()/name for name in names}
    require(all(p.is_file() for p in paths.values()), "completed probe artifacts missing; no summary of an incomplete run")
    hashes = {name:sha(p) for name,p in paths.items()}
    status, model, precheck = (load(paths[name]) for name in ("run_status.json","model_receipt.json","input_precheck.json"))
    require(status.get("state") == "completed" and status.get("passed") is True, "probe is not a completed successful run")
    require(status.get("manifest_sha256") == args.manifest_sha256, "run/manifest SHA link")
    require(status.get("code_sha256") == args.expected_probe_sha256, "run probe source differs from expected frozen code")
    require(status.get("output_sha256") == hashes["pose_outputs.jsonl"], "pose output SHA link")
    require(status.get("weights_sha256") == model.get("weights_sha256") == WEIGHTS_SHA256, "fixed model weight identity")
    require(status.get("candidate_count") == status.get("claimed_model_calls") == status.get("completed_model_calls") == 921, "921 completed single calls")
    require(status.get("batch_size") == 1 and status.get("diagnostic_only") is True, "probe scope")
    require(model.get("strict_load") is True and model.get("weights_only") is True and model.get("network_downloads") is False, "model loading receipt")
    require(model.get("audited_torchvision_version_gate_passed") is True and model.get("effective_parameter_gate_passed") is True, "model execution gates")
    require(model.get("keypoint_names") == list(KEYPOINT_NAMES) and model.get("wrist_indices_zero_based") == list(WRIST_INDICES), "keypoint/wrist identity")
    require(model["environment"]["torch"].split("+")[0] == "2.1.2" and model["environment"]["torchvision"].split("+")[0] == "0.16.2", "frozen framework versions")
    require(precheck.get("passed") is True and precheck.get("model_calls") == 0 and precheck.get("candidates_rgb_verified") == 921, "pre-model complete RGB check")
    checks = {r["video_id"]:r for r in precheck["full_video_checks"]}
    media = {r["video_id"]:r for r in precheck["media_checks"]}
    require(len(checks) == len(precheck["full_video_checks"]) == len(media) == len(precheck["media_checks"]) == 121
            and set(checks) == set(media) == set(videos), "precheck complete121 identity")
    candidate_counts = Counter(r["video_id"] for r in candidates.values())
    for vid,video in videos.items():
        require(checks[vid]["frame_count"] == video["frame_count"] and checks[vid]["rgb_candidates_verified"] == candidate_counts[vid], "precheck native frame/RGB counts")
        require(media[vid]["media_sha256"] == video["media_sha256"] and media[vid]["original_manifest_media_path"] == video["media_path"], "precheck media identity")
    claims = list(jsonl_rows(paths["invocations.jsonl"],candidates,False))
    require([(r["candidate_id"],r["phase"]) for r in claims] == expected_order
            and all(r.get("state") == "claimed_before_model_call" for r in claims), "unique invocation order/phase/state")
    overall = Group()
    groups = {family:Group() for family in families}
    phases = {phase:Group() for phase in ("smoke","remaining")}
    output_order = []
    pts_errors = []
    for row in jsonl_rows(paths["pose_outputs.jsonl"],candidates,True):
        source = candidates[row["candidate_id"]]
        output_order.append((row["candidate_id"],row["phase"]))
        for field in ("video_id","camera_family","native_frame_id","width","height","rgb_sha256","ball"):
            require(row[field] == source[field], "output/native identity mismatch: "+field)
        require(finite(row["pts_seconds"]), "nonfinite output PTS")
        error = abs(row["pts_seconds"]-source["pts_seconds"])
        require(error <= NUMERIC_EPSILON, "output native PTS identity")
        pts_errors.append(error)
        require(row["phase"] in phases and finite(row["model_call_seconds"]) and row["model_call_seconds"] >= 0, "output phase/time")
        validate_raw(row["raw"],row["person_count"],row["tensor_shapes"])
        overall.add(row)
        groups[row["camera_family"]].add(row)
        phases[row["phase"]].add(row)
    require(output_order == expected_order and len(output_order) == len(set(output_order)) == 921, "921 unique outputs and invocation order")
    expected_family_counts = Counter(r["camera_family"] for r in candidates.values())
    require(all(groups[f].candidate_count == expected_family_counts[f] for f in families), "source family coverage")
    require(phases["smoke"].candidate_count == 10 and phases["remaining"].candidate_count == 911, "phase counts")

    metrics = status["metrics"]
    for key in ("prepare_seconds","decode_seconds","model_call_seconds","output_seconds"):
        require(finite(metrics.get(key)) and metrics[key] >= 0, "missing/invalid timing component: "+key)
    require(finite(status.get("elapsed_seconds")) and status["elapsed_seconds"] >= 0, "invalid elapsed wall time")
    require(finite(precheck.get("elapsed_before_model_seconds")) and precheck["elapsed_before_model_seconds"] >= 0, "pre-model elapsed time")
    native_frames = sum(v["frame_count"] for v in videos.values())
    expected_decoded_frames = native_frames+phase_decoded_frames
    require(metrics.get("decoded_frames") == expected_decoded_frames, "decode count must include precheck and smoke/remaining passes")
    model_seconds_sum = math.fsum(overall.model_seconds)
    component_sum = metrics["prepare_seconds"]+metrics["model_call_seconds"]+metrics["output_seconds"]
    timing_checks = {
        "model_seconds_sum_matches_run_counter":close(model_seconds_sum,metrics["model_call_seconds"]),
        "decode_is_subset_of_prepare":metrics["decode_seconds"] <= metrics["prepare_seconds"]+NUMERIC_EPSILON,
        "precheck_elapsed_is_within_prepare":precheck["elapsed_before_model_seconds"] <= metrics["prepare_seconds"]+NUMERIC_EPSILON,
        "nonoverlapping_components_not_above_wall":component_sum <= status["elapsed_seconds"]+NUMERIC_EPSILON,
    }
    memory = {}
    for field in ("peak_cpu_rss_bytes","peak_gpu_allocated_bytes","peak_gpu_reserved_bytes"):
        value = status.get(field)
        require(value is None or integer(value), "invalid memory field: "+field)
        memory[field] = value
    if memory["peak_gpu_allocated_bytes"] is not None and memory["peak_gpu_reserved_bytes"] is not None:
        timing_checks["gpu_peak_reserved_not_below_allocated"] = memory["peak_gpu_reserved_bytes"] >= memory["peak_gpu_allocated_bytes"]
    for name,path in paths.items():
        require(sha(path) == hashes[name], "artifact changed during summary: "+name)
    require(sha(manifest_path) == args.manifest_sha256, "manifest changed during summary")
    result = {
        "schema":"label_free_pose_descriptive_summary.v1","created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"identity_complete_and_timing_reconciled" if all(timing_checks.values()) else "identity_complete_with_timing_reconciliation_warning",
        "summary_code_sha256":sha(Path(__file__)),
        "inputs":{"manifest":{"path":str(manifest_path),"sha256":args.manifest_sha256},
                  "probe_artifacts":{name:{"path":str(paths[name]),"sha256":hashes[name]} for name in names},
                  "expected_probe_code_sha256":args.expected_probe_sha256,"model_weights_sha256":WEIGHTS_SHA256},
        "identity_checks":{"candidates":921,"videos":121,"camera_families":10,"smoke":10,"remaining":911,
            "claimed_once_and_completed_once":True,"outputs_match_invocation_order":True,
            "native_frame_no_extra_minus_one":True,"rgb_hashes_and_ball_xy_conf_exact":True,
            "output_pts_max_absolute_error_seconds":max(pts_errors),"all121_media_and_precheck_counts_match":True,
            "protected_payload_records_read":0},
        "definitions":{"score_quantiles":"Linear interpolation of sorted raw values; descriptors only, never thresholds.",
            "persons":"All model-returned persons, including every raw score; no additional threshold, person selection or score clipping. The frozen model's internal defaults still constrain its outputs.",
            "wrist_distance":"For each returned person and wrist index9/10: sqrt(((wrist_x-ball_x)/width)^2 + ((wrist_y-ball_y)/height)^2). Keep all such distances; nearest is the minimum across both wrists of every returned person.",
            "empty_person_output":"No wrist distance is fabricated when no person is returned; absence is counted separately.",
            "v_field":"Raw third keypoint component is summarized without interpreting it as visibility, reliability or calibrated confidence.",
            "grouping":"Frozen camera_family and smoke/remaining only; no label, model-effect or best-image selection."},
        "overall":overall.summary(),
        "by_camera_family":{family:groups[family].summary() for family in families},
        "by_phase":{phase:phases[phase].summary() for phase in phases},
        "model_receipt_context":{"architecture":model.get("architecture"),"environment":model.get("environment"),
            "effective_defaults":model.get("effective_defaults"),"raw_output_retention":model.get("raw_output_retention"),
            "visibility_note":model.get("visibility_note")},
        "timing":{"reported_metrics":metrics,"reported_wall_elapsed_seconds":status["elapsed_seconds"],
            "precheck_elapsed_before_model_seconds":precheck["elapsed_before_model_seconds"],
            "sum_per_candidate_synchronized_model_seconds":model_seconds_sum,
            "model_counter_minus_row_sum_seconds":metrics["model_call_seconds"]-model_seconds_sum,
            "nonoverlapping_component_sum_seconds":component_sum,
            "wall_minus_nonoverlapping_components_seconds":status["elapsed_seconds"]-component_sum,
            "native_source_frames":native_frames,"phase_decode_frames_including_repeated_videos":phase_decoded_frames,
            "expected_total_decoded_frames_including_precheck":expected_decoded_frames,
            "checks":timing_checks,"reported_note":status.get("timing_note"),
            "scope":"decode_seconds is inside prepare_seconds; never add decode again. Prepare includes startup/import/model-loading and input preparation. Per-candidate model time is CUDA-synchronized batch1. These are sparse-candidate probe timings, not full-chain inference FPS; no FPS is calculated."},
        "memory":{"values":memory,"scope":"CPU value is the probe process peak RSS; GPU values are this process/device PyTorch allocator peaks after its reset. They are not total device use, other-process memory, or full-chain resource cost. Null means unavailable, not zero."},
        "limits":["Two-dimensional proximity to a predicted wrist neither proves a racket hit nor establishes that the selected wrist belongs to the interacting player.",
            "Nearest distances can decrease as more persons are returned; person-count and score distributions must remain visible.",
            "No additional reliability/visibility decision is derived, and no raw person or keypoint score is treated as calibrated.",
            "This label-free overview cannot report classification accuracy, event precision/recall/F1, or generalization.",
            "Any timing reconciliation warning must be resolved before using the timings as cost evidence."],
        "operations":{"thresholds_fitted_or_scanned":0,"new_person_or_keypoint_score_filters":0,"training":0,"model_inference":0,
            "event_scoring":0,"visual_sample_selection":0,"labels_or_dataset_read":False,"server_connections":0},
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status":result["status"],"output":str(output),"sha256":sha(output),
        "candidates":overall.candidate_count,"persons":sum(k*v for k,v in overall.person_counts.items()),
        "zero_person_candidates":overall.person_counts.get(0,0),"timing_checks":timing_checks},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=EXP/"data/inputs_v001.json")
    parser.add_argument("--manifest-sha256",default=MANIFEST_SHA256)
    parser.add_argument("--expected-probe-sha256",default=PROBE_SHA256)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=EXP/"analysis/pose_summary_v001.json")
    args = parser.parse_args()
    try:
        summarize(args)
    except Exception as error:
        print(json.dumps({"status":"refused_or_failed_summary","error_type":type(error).__name__,"error":str(error)},ensure_ascii=False),file=sys.stderr)
        raise
