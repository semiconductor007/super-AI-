"""Inventory frozen development121 geometry; no fit, inference, or threshold search.

The unrestricted 7574 already-inferred windows are kept separately from the
360 selected legacy nominations. Annotation and existing OOF model scores are
separate namespaces and are never included in geometry_features.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / "experiments/20261106_streaming_3d_restore"
PARENT = ROOT / "experiments/20261105_coverage_aware_events"
DATA = PARENT / "runs/dataset_v001"
CACHE = OLD / "runs/cached_fusion_v002"
SPATIAL = ROOT / "experiments/20261104_spatial_event_context/runs/server_spatial_v001/collection_20261104T122136070848Z/extracted/runs/spatial_v001/videos"
OUTPUT = EXP / "runs/geometry_inventory_v001"
sys.path.insert(0, str(OLD / "versions/v001/participant/pingpang/participant"))
from streaming_3d_v001.events import _window


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


INPUTS = {}


def load(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        assert digest == expected, str(path)
    INPUTS[path.relative_to(ROOT).as_posix()] = digest
    return json.loads(raw.decode("utf-8-sig"))


def jsonl(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        assert digest == expected, str(path)
    INPUTS[path.relative_to(ROOT).as_posix()] = digest
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def mean(values):
    return sum(values) / len(values) if values else None


def distribution(values):
    present = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not present:
        return dict(n=0, missing=len(values))
    return dict(n=len(present), missing=len(values)-len(present), mean=mean(present),
                **dict(zip(("min", "p10", "p25", "median", "p75", "p90", "max"),
                           [float(x) for x in np.quantile(present, [0, .1, .25, .5, .75, .9, 1])])) )


def feature_record(window, evidence, candidate, observations):
    meta = evidence["meta"]
    checked = _window(window, meta["width"], meta["height"], meta["frame_count"])
    reference = evidence["reference"]
    attempt = next(x for x in reference["attempts"] if x["frame_id"] == reference["selected_frame_id"])
    frames, times = window["native_frames"], window["actual_times_seconds"]
    z, xyz = window["legacy_z_bottom_m"], window["legacy_world_xyz_m"]
    i = window["center_token_index"]
    regs = {x["frame_id"]: x for x in evidence["registration"]}
    center_reg = regs[frames[i]]
    stats = center_reg.get("stats_canonical", center_reg.get("stats", {}))
    regstats = [regs[f].get("stats_canonical", regs[f].get("stats", {})) for f in frames]
    quality, geo = window["quality"], attempt["geometry"]
    residuals = geo.get("extra_residuals_px", [])
    peaks = [x for x,v in zip(attempt.get("raw_peak", []), attempt.get("visibility", [])) if v]
    confs = [observations[f]["center_observation"]["conf"] for f in frames]
    left_dt, right_dt = times[i]-times[i-2], times[i+2]-times[i]
    x, y, _ = xyz[i]
    f = dict(z_bottom_m=z[i], abs_z_bottom_m=abs(z[i]),
        world_x_m=x, world_y_m=y, table_edge_margin_m=min(x,1.525-x,y,2.74-y),
        table_x_edge_margin_m=min(x,1.525-x), table_y_edge_margin_m=min(y,2.74-y),
        z_left_slope_m_s=checked["left_slope_m_per_second"],
        z_right_slope_m_s=checked["right_slope_m_per_second"],
        z_slope_change_m_s=checked["right_slope_m_per_second"]-checked["left_slope_m_per_second"],
        z_curvature_m_s2=2*(checked["right_slope_m_per_second"]-checked["left_slope_m_per_second"])/(left_dt+right_dt),
        z_range_m=max(z)-min(z), z_std_m=statistics.pstdev(z),
        center_minus_window_min_z_m=z[i]-min(z),
        left_support_s=times[i]-times[0], right_support_s=times[-1]-times[i],
        left_two_observation_span_s=left_dt, right_two_observation_span_s=right_dt,
        observation_count=len(frames), left_count=i, right_count=len(frames)-i-1,
        observation_max_gap_s=quality["max_gap_seconds"],
        missing_native_count=len(quality["missing_native_frame_ids"]),
        low_confidence_count=len(quality["low_confidence_frame_ids"]),
        unavailable_registration_count=len(quality["unavailable_registration_frame_ids"]),
        contiguous_observations=int(quality["contiguous_native_observations"]),
        center_observation_confidence=candidate["center_observation"]["conf"],
        minimum_observation_confidence=min(confs), mean_observation_confidence=mean(confs),
        reference_time_distance_s=abs(times[i]-attempt["pts_seconds"]),
        reference_visible_fraction=mean(attempt["visibility"]),
        reference_effective_visible_fraction=mean(attempt["effective_visibility"]),
        reference_peak_min=min(peaks) if peaks else None, reference_peak_mean=mean(peaks),
        reference_residual_mean_over_limit=mean(residuals)/geo["limit_px"] if residuals else None,
        reference_residual_max_over_limit=max(residuals)/geo["limit_px"] if residuals else None,
        reference_repair_used=int(attempt.get("branch") != "strict"))
    for offset, name in [(-2,"left2"),(-1,"left1"),(1,"right1"),(2,"right2")]:
        f["z_"+name+"_minus_center_m"] = z[i+offset]-z[i]
    for name in ("train_inlier_ratio", "holdout_median_px", "holdout_p75_px", "scale", "rotation_degrees", "table_centroid_displacement_px"):
        f["registration_center_"+name] = stats.get(name)
    for name in ("train_inlier_ratio", "holdout_p75_px"):
        vals = [s[name] for s in regstats if name in s]
        f["registration_window_min_"+name] = min(vals) if vals else None
        f["registration_window_max_"+name] = max(vals) if vals else None
    for axis, ai in [("x",0),("y",1)]:
        f["world_"+axis+"_left_velocity_m_s"] = (xyz[i][ai]-xyz[i-2][ai])/left_dt
        f["world_"+axis+"_right_velocity_m_s"] = (xyz[i+2][ai]-xyz[i][ai])/right_dt
        for label, points in [("native", window["native_xy"]), ("registered", window["registered_xy"])]:
            size = meta["width"] if ai == 0 else meta["height"]
            f[label+"_"+axis+"_left_velocity_image_s"] = (points[i][ai]-points[i-2][ai])/left_dt/size
            f[label+"_"+axis+"_right_velocity_image_s"] = (points[i+2][ai]-points[i][ai])/right_dt/size
    assert all(value is None or math.isfinite(float(value)) for value in f.values())
    return f, checked, dict(reference_frame_id=attempt["frame_id"], reference_branch=attempt.get("branch"),
        center_registration_method=center_reg.get("registration_method"),
        native_frames=frames, actual_times_seconds=times, native_xy=window["native_xy"],
        registered_xy=window["registered_xy"], legacy_world_xyz_m=xyz, legacy_z_bottom_m=z)


def execute():
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(load(allowed_path)["video_ids"])
    assert len(allowed) == 121
    seal = load(CACHE / "input_seal.json")
    assert set(seal["spatial"]) == allowed
    assert sha(allowed_path) == seal["inputs"][allowed_path.relative_to(ROOT).as_posix()]
    # Establish isolated artifact scope from safe metadata BEFORE reading index,
    # supervision, predictions, or scores. These are not mixed 154/66 files.
    manifest = load(DATA / "manifest.json")
    assert manifest["schema"] == "dense_native121_center_events.v1"
    assert manifest["counts"]["videos"] == 121 and set(manifest["pool_diagnostics"]) == allowed
    receipt = load(PARENT / "analysis/combined_runtime_v002.json")
    assert receipt["passed"] and not receipt["protected33_used"]
    assert {x["video_id"] for x in receipt["videos"]} == allowed
    index = jsonl(DATA / "index.jsonl", manifest["output_sha256"]["index.jsonl"])
    assert all(x["video_id"] in allowed and x["row_index"] == i for i,x in enumerate(index))
    assert sha(DATA / "index.jsonl") == seal["inputs"][(DATA / "index.jsonl").relative_to(ROOT).as_posix()]
    supervision = load(DATA / "supervision.json", manifest["output_sha256"]["supervision.json"])
    folds = load(DATA / "folds.json", manifest["output_sha256"]["folds.json"])["folds"]
    branches = jsonl(PARENT / "runs/combined_runtime_v001/predictions.jsonl", receipt["predictions_sha256"])
    assert {x["video_id"] for x in branches} == allowed
    report = load(PARENT / "runs/lofo_v001/report.json")
    assert not report["protected33_used"] and report["dataset_manifest_sha256"] == sha(DATA / "manifest.json")
    scores_path = PARENT / "runs/lofo_v001/oof_probabilities.npy"
    INPUTS[scores_path.relative_to(ROOT).as_posix()] = sha(scores_path)
    scores = np.load(scores_path, allow_pickle=False)
    assert scores.shape == (len(index), 3) and np.isfinite(scores).all()
    assert np.allclose(scores.sum(axis=1), 1., atol=1e-5)
    nominations = load(CACHE / "3d_nominations.json")
    differences = load(CACHE / "event_differences.json")
    before_path = PARENT / "runs/lofo_v001/evaluation/window_dense_union/strict.json"
    before = load(before_path, seal["inputs"][before_path.relative_to(ROOT).as_posix()])
    after = load(CACHE / "strict.json")
    assert all(x["video_id"] in allowed for x in nominations)
    assert all(x["clip_id"] in allowed for result in (before,after) for x in result["event_outcomes"])
    family = {vid:fold["held_out_family"] for fold in folds for vid in fold["held_out_video_ids"]}
    fold_id = {vid:fold["fold_id"] for fold in folds for vid in fold["held_out_video_ids"]}
    assert set(family) == allowed
    observations = {vid:{} for vid in allowed}
    for row in index:
        observations[row["video_id"]][row["native_frame"]] = row
        assert row["camera_family"] == family[row["video_id"]]
    branch_by_key = defaultdict(dict)
    for video in branches:
        for branch in ("dense", "window", "union"):
            for row in video[branch]:
                branch_by_key[(video["video_id"],row["frame_id"])][branch] = row
    bag_by_row = {}
    for bag in supervision["bags"]:
        assert bag["video_id"] in allowed
        for row in bag["indices"]:
            assert row not in bag_by_row
            bag_by_row[row] = bag
    background = set(supervision["background_indices"])
    excluded = {x["row_index"]:x for x in supervision["excluded_candidates"]}
    assert set(bag_by_row).isdisjoint(background) and set(bag_by_row).isdisjoint(excluded)
    assert set(bag_by_row)|background|set(excluded) == set(range(len(index)))
    nomination_by_key = {(x["video_id"],x["frame_id"]):x for x in nominations}
    old_output = {(x["clip_id"],x["native_frame_id"]):x for x in before["event_outcomes"]}
    new_output = {(x["clip_id"],x["native_frame_id"]):x for x in after["event_outcomes"]}
    added = {key:new_output[key] for key in new_output.keys()-old_output.keys()}
    removed = {key:old_output[key] for key in old_output.keys()-new_output.keys()}
    matches = {x["prediction_id"]:x["event_id"] for x in after["matching"]["pairs"]}
    old_hit = {x["event_id"] for x in before["matching"]["pairs"]}
    new_hit = set(matches.values())
    recovered = new_hit-old_hit
    assert sorted(recovered) == differences["recovered_event_ids"] and not old_hit-new_hit
    assert len(added)==124 and len(removed)==42 and len(nominations)==360 and len(recovered)==18
    rows, video_rows = [], []
    for vid in sorted(allowed):
        assert vid in allowed and all(c not in vid for c in "/\\:")
        evidence_path, receipt_path = SPATIAL/vid/"evidence.json", SPATIAL/vid/"receipt.json"
        spatial_receipt = load(receipt_path, seal["spatial"][vid]["receipt_sha256"])
        evidence = load(evidence_path, seal["spatial"][vid]["evidence_sha256"])
        assert evidence["video_id"] == spatial_receipt["video_id"] == vid
        assert spatial_receipt["status"] == "completed" and sha(evidence_path) == spatial_receipt["evidence_sha256"]
        count = 0
        for window in evidence["windows"]:
            if window["status"] != "inferred":
                continue
            frame = window["center_frame_id"]
            key = (vid,frame)
            candidate = observations[vid][frame]
            assert window["candidate_id"] == candidate["candidate_id"]
            assert window["center_pts_seconds"] == candidate["native_pts_seconds"]
            assert window["center_xy"] == [candidate["center_observation"][k] for k in ("x","y")]
            features, checked, raw = feature_record(window,evidence,candidate,observations[vid])
            nominated = checked["center_is_valley"] and checked["height_pass"] and checked["xy_pass"]
            assert nominated == (key in nomination_by_key)
            if nominated:
                assert all(nomination_by_key[key][k] == v for k,v in checked.items())
            dense_row = candidate["row_index"]
            if dense_row in bag_by_row:
                bag = bag_by_row[dense_row]
                annotation = dict(status="event_bag_member", event_id=bag["event_id"],
                    bag_index=bag["bag_index"], kind=bag["kind"], class_id=bag["class_id"])
            elif dense_row in background:
                annotation = dict(status="known_background", class_id=2)
            else:
                annotation = dict(status="excluded", **excluded[dense_row])
            score = [float(x) for x in scores[dense_row]]
            selected = branch_by_key.get(key,{})
            assessment = new_output[key]["assessment"] if key in new_output else None
            event_id = matches.get(new_output[key]["prediction_id"]) if key in new_output else None
            row = dict(candidate_id=candidate["candidate_id"], video_id=vid,
                native_frame_id=frame, native_pts_seconds=window["center_pts_seconds"],
                native_xy=window["center_xy"], dense_row_index=dense_row,
                camera_family=family[vid], fold_id=fold_id[vid],
                geometry_features=features, raw_geometry_evidence=raw,
                legacy_gate=dict(nominated=nominated, center_is_valley=checked["center_is_valley"],
                    height_pass=checked["height_pass"], xy_pass=checked["xy_pass"]),
                annotation=annotation,
                diagnostic_2d=dict(dense_oof_probabilities=score,
                    dense_oof_table_margin=math.log(max(score[0],1e-30))-math.log(max(score[1],score[2],1e-30)),
                    selected_branches={name:dict(probabilities=r["probabilities"], reward=r["reward"])
                        for name,r in selected.items()},
                    use="Diagnostic only; excluded from geometry training feature schema"),
                legacy_outcome=dict(selected_final=key in new_output, present_in_2d=key in old_output,
                    added_output=key in added, assessment=assessment, matched_event_id=event_id,
                    recovered_event=event_id in recovered if event_id else False),
                provenance=dict(evidence_path=evidence_path.relative_to(ROOT).as_posix(),
                    evidence_sha256=seal["spatial"][vid]["evidence_sha256"],
                    window_candidate_id=window["candidate_id"], index_row=dense_row))
            rows.append(row); count += 1
        video_rows.append(dict(video_id=vid,camera_family=family[vid],
            reference_status=evidence["reference"]["status"], inferred_windows=count))
    assert len(rows)==7574
    by_key={(r["video_id"],r["native_frame_id"]):r for r in rows}
    assert set(nomination_by_key).issubset(by_key) and set(added).issubset(nomination_by_key)
    nominees=[by_key[k] for k in sorted(nomination_by_key)]
    added_rows=[by_key[k] for k in sorted(added)]
    recovered_rows=[r for r in added_rows if r["legacy_outcome"]["recovered_event"]]
    assert len(recovered_rows)==18
    counts=Counter(r["legacy_outcome"]["assessment"] for r in added_rows)
    assert counts==dict(tp=50,fp_in_evaluable_range=66,unknown_excluded=8)
    fields=list(rows[0]["geometry_features"])
    assert all(list(r["geometry_features"])==fields for r in rows)
    partitions={"added_tp":[r for r in added_rows if r["legacy_outcome"]["assessment"]=="tp"],
        "added_fp":[r for r in added_rows if r["legacy_outcome"]["assessment"]=="fp_in_evaluable_range"],
        "added_excluded":[r for r in added_rows if r["legacy_outcome"]["assessment"]=="unknown_excluded"],
        "recovered_18":recovered_rows, "all_nominations":nominees, "all_inferred_windows":rows}
    stats={group:{name:distribution([r["geometry_features"][name] for r in members]) for name in fields}
           for group,members in partitions.items()}
    for group,members in partitions.items():
        stats[group]["diagnostic_dense_oof_table_probability"]=distribution([r["diagnostic_2d"]["dense_oof_probabilities"][0] for r in members])
        stats[group]["diagnostic_dense_oof_table_margin"]=distribution([r["diagnostic_2d"]["dense_oof_table_margin"] for r in members])
    inferred_indices={r["dense_row_index"] for r in rows}
    supported_bags=[dict(**{k:v for k,v in bag.items() if k!="indices"},
        original_dense_indices=bag["indices"], inferred_dense_indices=[i for i in bag["indices"] if i in inferred_indices])
        for bag in supervision["bags"] if any(i in inferred_indices for i in bag["indices"])]
    source_rows=[]
    for source in sorted(set(family.values())):
        sr=[r for r in rows if r["camera_family"]==source]
        sa=[r for r in added_rows if r["camera_family"]==source]
        bags=[b for b in supported_bags if family[b["video_id"]]==source]
        source_rows.append(dict(camera_family=source, videos=sum(f==source for f in family.values()),
            videos_with_inferred_windows=len({r["video_id"] for r in sr}), inferred_windows=len(sr),
            nominations=sum(r["legacy_gate"]["nominated"] for r in sr),
            added_assessments=dict(Counter(r["legacy_outcome"]["assessment"] for r in sa)),
            recovered_events=sum(r["legacy_outcome"]["recovered_event"] for r in sa),
            supported_bags=dict(Counter(b["kind"] for b in bags)),
            annotation_rows=dict(Counter(r["annotation"]["status"] for r in sr)),
            feature_distributions={group:{name:distribution([r["geometry_features"][name] for r in sa
                if r["legacy_outcome"]["assessment"]==assessment]) for name in fields}
                for group,assessment in [("added_tp","tp"),("added_fp","fp_in_evaluable_range")]}))
    schema=dict(schema="geometry_decision.inventory.v1", geometry_feature_names=fields,
        identity_fields=["candidate_id","video_id","native_frame_id","native_pts_seconds","native_xy","dense_row_index"],
        grouping_only=["camera_family","fold_id"],
        forbidden_as_geometry_model_inputs=["annotation","diagnostic_2d","legacy_outcome","legacy_gate","provenance"],
        null_policy="Missing quantities remain null; normalization/imputation must be fitted only on legal training-fold rows",
        annotation_semantics=supervision["semantics"],
        neighborhood="Two actual observations on each side; feature slopes divide by actual PTS intervals",
        height_semantics="Public monocular model estimate relative to its table frame, not measured physical truth",
        spatial_scope="All existing inferred windows before legacy valley/height/table-XY gates, no new model call",
        scores_semantics="Original dense source-held-out probabilities and original selected branch outputs, diagnostics only; no fabricated score")
    save(OUTPUT/"schema.json",schema)
    write_rows(OUTPUT/"all_inferred_windows.jsonl",rows)
    write_rows(OUTPUT/"legacy_nominations.jsonl",nominees)
    write_rows(OUTPUT/"added_outputs.jsonl",added_rows)
    write_rows(OUTPUT/"recovered_events.jsonl",recovered_rows)
    save(OUTPUT/"supported_supervision_bags.json",dict(bags=supported_bags,
        background_dense_indices=sorted(background & inferred_indices),
        excluded_dense_indices=sorted(set(excluded)&inferred_indices),
        original_supervision_sha256=sha(DATA/"supervision.json"),
        semantics="Intersect original safe event bags with existing inferred candidates; bag members are not individually positive"))
    save(OUTPUT/"input_seal.json",dict(inputs=INPUTS,
        source_sha256={Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__)),
            (OLD/"versions/v001/participant/pingpang/participant/streaming_3d_v001/events.py").relative_to(ROOT).as_posix():
            sha(OLD/"versions/v001/participant/pingpang/participant/streaming_3d_v001/events.py")}))
    feature_paths=["schema.json","all_inferred_windows.jsonl","legacy_nominations.jsonl","added_outputs.jsonl",
        "recovered_events.jsonl","supported_supervision_bags.json","input_seal.json"]
    result=dict(schema="geometry_decision.evidence.v1", generated_utc=datetime.now(timezone.utc).isoformat(),passed=True,
        processed_videos=121, source_families=10,
        counts=dict(all_inferred_windows=len(rows), all_nominations=len(nominees),
            added_outputs=len(added_rows),added_output_assessments=dict(counts),
            recovered_events=len(recovered_rows), added_tp_on_previously_matched_events=50-len(recovered_rows),
            removed_outputs=len(removed),lost_events=0,
            supported_supervision_bags=dict(Counter(b["kind"] for b in supported_bags)),
            annotation_rows=dict(Counter(r["annotation"]["status"] for r in rows)),
            videos_with_inferred_windows=len({r["video_id"] for r in rows}),
            sources_with_inferred_windows=len({r["camera_family"] for r in rows})),
        definitions=dict(nominations="All 3D centers passing the existing valley, absolute-bottom-height<=0.05m and table-XY gates before final conflict selection",
            added_outputs="Final fused native frames absent from the fixed 2D output set; includes event-frame replacements",
            recovered_events="GT event IDs newly present in the fixed strict match; 18, not all 50 added TP outputs"),
        no_10cm_fp_explanation=dict(all_nominations_abs_bottom_le_005=all(abs(r["geometry_features"]["z_bottom_m"])<=.05 for r in nominees),
            added_fp_abs_bottom_max_m=max(abs(r["geometry_features"]["z_bottom_m"]) for r in partitions["added_fp"]),
            statement="The 66 added FP are already inside the 5cm model-estimated bottom-height band. A >10cm bottom-height explanation contradicts these cached nominations. This is not proof of true physical contact."),
        distributions=stats,per_source=source_rows,per_video=video_rows,
        recovered_event_ids=sorted(recovered),
        schema_path=(OUTPUT/"schema.json").relative_to(ROOT).as_posix(),
        outputs={name:sha(OUTPUT/name) for name in feature_paths},
        training_runs=0,new_model_forward=0,new_scoring_runs=0,threshold_searches=0,public15_used=False,protected33_used=False,ssh=False,
        limitations=["Descriptive reuse of repeatedly exposed development121; not independent generalization or trained separation.",
            "Nominated TP/FP height distributions are truncated by prior valley, height and XY gates, plus final selection.",
            "Window count is not independent event count; safe original event bags and source groups remain required.",
            "Quality and geometric magnitude can encode source/camera differences; pooled separation alone cannot justify a rule.",
            "2D OOF predictions are diagnostics only; directly using them in another outer LOFO learner can leak held-source information through other folds.",
            "This inventory reuses existing batch geometry; no streaming runtime speed or output equivalence is newly established."])
    save(OUTPUT/"report.json",result)
    save(EXP/"analysis/geometry_evidence_v001.json",result)
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve previous inventory runs")
    OUTPUT.mkdir(parents=True)
    tick=time.perf_counter()
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,pid=os.getpid(),
                source_sha256=sha(Path(__file__)),completed=False,exit_code=1)
    try:
        result=execute()
        message=json.dumps(dict(passed=result["passed"],counts=result["counts"],
            no_10cm_fp_explanation=result["no_10cm_fp_explanation"]),ensure_ascii=False)
        (OUTPUT/"console.log").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)
        status.update(completed=True,exit_code=0)
    except BaseException:
        status["error"]=traceback.format_exc()
        (OUTPUT/"console.log").write_text(status["error"],encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        (OUTPUT/"run_status.json").write_text(json.dumps(status,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (OUTPUT/"exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")


if __name__ == "__main__":
    main()
