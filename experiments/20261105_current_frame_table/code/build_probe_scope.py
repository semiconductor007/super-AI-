"""Fixed10 scope and saved OOF target-size estimate, without GT or inference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DENSE = ROOT / "experiments/20261105_coverage_aware_events"
SPATIAL = ROOT / "experiments/20261104_spatial_event_context"
IDS = ("00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001")
PREDICTIONS = {
    "dense": DENSE / "runs/lofo_v001/evaluation/dense_context/predictions.json",
    "window": ROOT / "experiments/20261104_event_presence_location/runs/lofo_v001/evaluation/window_events/predictions.json",
}
INDEX = DENSE / "runs/dataset_v001/index.jsonl"
MANIFEST = SPATIAL / "runs/dataset_v001/manifest.json"
FEATURES = SPATIAL / "versions/v001/participant/pingpang/participant/spatial_event_context_v001/features.py"
REFERENCE = EXP / "versions/v001/participant/pingpang/participant/reference_native_evidence_v001/reference_repair"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
OLD_PLAN = ROOT / "experiments/20261103_native_dual_evidence/data/evidence_plan_v001.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert EXP.is_dir() and set(IDS) <= set(read(ALLOWED)["video_ids"])
    input_paths = [Path(__file__), INDEX, MANIFEST, FEATURES, ALLOWED, OLD_PLAN,
                   REFERENCE / "geometry.py", REFERENCE / "_legacy_quality.py", *PREDICTIONS.values()]
    sources = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in input_paths}
    candidates = {(r["video_id"], r["native_frame"]): r
                  for r in (json.loads(line) for line in INDEX.read_text(encoding="utf-8-sig").splitlines())
                  if r["video_id"] in IDS}
    branches = {}
    for branch, path in PREDICTIONS.items():
        selected = [p for p in read(path) if p["clip_id"] in IDS]
        branches[branch] = {(p["clip_id"], p["native_frame_id"]): p for p in selected}
        assert len(branches[branch]) == len(selected)
        for key, p in branches[branch].items():
            row = candidates[key]
            assert p["native_frame_id"] == p["frame_id"] == row["native_frame"]
            assert p["pts_seconds"] == row["native_pts_seconds"]
            assert [p["x"], p["y"]] == [row["center_observation"][k] for k in ("x", "y")]
    union_keys = set(branches["dense"]) | set(branches["window"])
    spec = importlib.util.spec_from_file_location("probe_saved_spatial_geometry", FEATURES)
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    manifest = read(MANIFEST)
    evidence_root = Path(manifest["evidence_root"])
    per_video, target_rows, timing = [], [], Counter()
    for video in IDS:
        evidence_path = evidence_root / "videos" / video / "evidence.json"
        digest = sha(evidence_path)
        assert digest == manifest["evidence_sha256"][str(evidence_path.relative_to(evidence_root))]
        sources[str(evidence_path.relative_to(ROOT)).replace("\\", "/")] = digest
        evidence = read(evidence_path)
        spatial = feature.SpatialEvidence(evidence)
        targets = sorted(k for k in union_keys if k[0] == video)
        dense_keys = {k for k in branches["dense"] if k[0] == video}
        window_keys = {k for k in branches["window"] if k[0] == video}
        geometry_states = Counter()
        for key in targets:
            row = candidates[key]
            registration = spatial.registrations.get(key[1])
            registered = registration is not None and registration["status"] == "accepted"
            state = "missing_reference" if not spatial.reference_available else "missing_registration"
            if registered and spatial.reference_available:
                xy = [row["center_observation"][k] for k in ("x", "y")]
                reference_xy = feature._project(feature._matrix(registration["H_source_to_reference"]), xy)
                plane_xy = feature._project(spatial.inverse_plane, reference_xy) if reference_xy is not None else None
                state = "available" if plane_xy is not None else "projection_at_horizon"
            geometry_states[state] += 1
            target_rows.append(dict(video_id=video, frame_id=key[1], pts_seconds=row["native_pts_seconds"],
                x=row["center_observation"]["x"], y=row["center_observation"]["y"],
                branches=[name for name in branches if key in branches[name]],
                previous_table_geometry=state))
        family = next(r["camera_family"] for (vid, _), r in candidates.items() if vid == video)
        per_video.append(dict(video_id=video, camera_family=family, native_frames=evidence["meta"]["frame_count"],
            dense_events=len(dense_keys), window_events=len(window_keys), shared_frames=len(dense_keys & window_keys),
            deduplicated_target_frames=len(targets), previous_reference_available=spatial.reference_available,
            previous_reference_frame=evidence["reference"]["selected_frame_id"],
            previous_reference_branch=spatial.reference["branch"] if spatial.reference_available else None,
            previous_target_geometry=dict(geometry_states), previous_collected_centers=len(evidence["windows"])))
        timing.update(evidence["timing_seconds"])
    total_states = Counter(row["previous_table_geometry"] for row in target_rows)
    report = dict(schema="current_frame_table_fixed10_probe_scope.v1",
        prepared_utc=datetime.now(timezone.utc).isoformat(), fixed_video_ids=list(IDS),
        selection_basis="Reuse all10 videos fixed on2026-11-03 for source coverage; no GT selection or easier-video substitution",
        target_estimate=dict(dense_events=len(branches["dense"]), window_events=len(branches["window"]),
            shared_frames=len(set(branches["dense"]) & set(branches["window"])),
            deduplicated_frames=len(union_keys), video_frames=sum(v["native_frames"] for v in per_video),
            previous_reference_videos=sum(v["previous_reference_available"] for v in per_video),
            previous_target_geometry=dict(total_states),
            limitation="These are saved source-held-out OOF outputs only. Server full121 deployment weights select actual targets online; do not enforce equality to this count or frame list"),
        per_video=per_video, oof_reference_targets=target_rows,
        fixed_runtime_contract=[
            "Keep the actual deployment DENSE and WINDOW branch outputs unchanged, including native frame, PTS, XY and event selection",
            "Actual table targets equal the deduplicated union of those two current-run branch outputs; process each native frame once",
            "Table and ball coordinates belong to exactly the same native decoded frame/PTS/width/height; no fixed25FPS assumption or extra frame shift",
            "No lifting, cross-frame registration, camera-calibration optimizer, new contact training or event filtering in this probe",
            "Ordinary missing/invalid table geometry remains unavailable; never reinterpret it as background or a reason to delete a2D event",
            "Nonfinite model outputs and execution faults are errors, not ordinary missing geometry"],
        reusable_quality=dict(actual_probe_policy="Reuse existing evaluate_reference strict+repair unchanged; geometry uses its original four-corner H, not a new fit",
            corners=[0, 1, 4, 5], polygon_order=[0, 1, 5, 4],
            prerequisites="All four raw visible corners in native image, convex nondegenerate quadrilateral; fixed four-corner H",
            strict="At least3 visible in-image extra planar points; all held-out projection residuals<=10*height/1080 pixels",
            repair="Only extra_planar_disagreement may be repaired; inlier support must cover11,12,left{2,6},right{3,7}; no H refit or invented points",
            raw_and_effective_visibility="Preserve raw13 points, peaks and visibility; retain existing excluded planar IDs and effective visibility as evidence",
            nonplanar_points=[9, 10],
            limitation="Extra points are other predictions of the same network, not independent measurements; passing is supported geometry, not physical calibration"),
        current_frame_projection=dict(
            reusable="Invert the accepted current-frame plane-to-image H and project the same-frame observed ball XY, retaining horizon/unavailable checks and native dimensions",
            normalized_coordinates="u=x_plane/1.37, v=y_plane/0.7625; old edge margin=min(1-abs(u),1-abs(v)) may be recorded descriptively",
            avoid="Do not call the projected plane intersection ballXYZ, true contact position, height, contact evidence or proof that an outside ray is a false positive",
            benefit_hypothesis="Same-frame table evidence removes the need to align each target to a separate reference frame; per-frame occlusion and jitter may reduce reliability"),
        acceptance_questions=[
            "Did every actual target produce an explicit available/unavailable record with the original event outputs unchanged?",
            "Which originally unavailable target frames/videos gain current-frame table geometry, and which formerly available targets lose it? Compare only matched frames from the same actual set",
            "How much wall time is spent in model loading, target decode/seek, image prepare/transfer, synchronized table forward, output decode/geometry and full probe?",
            "Does native frame/PTS/XY remain exact, including target deduplication and end-of-stream lifecycle?"],
        cost_boundaries=dict(existing_full_spatial10_seconds=dict(timing),
            existing_collection_scope="Prior dense-center collection, including lifting and registration; not a like-for-like runtime benchmark for the sparse current-frame probe",
            report_required="Record actual target count/model calls, frame decode count, memory observations, per-phase time and full wall time. Official FPS requires a later complete official-runner comparison",
            no_prejudged_gate="No predeclared50FPS pass/fail claim from this isolated probe; no candidate adoption from10-video score or hardfilter results"),
        primary_reference=dict(url="https://huggingface.co/KieDani/upliftingtabletennis_tablekeypoints/blob/main/README.md",
            checked_date="2026-11-05", applicable="Author model detects13 keypoints on single frames; tutorial explicitly describes temporal jitter and occlusion failures",
            not_in_scope="AuxiliaryHRNet, DBScan temporal filtering and intrinsic/extrinsic camera calibration are separate mechanisms, not silently included"),
        pre_execution_scope_amendment=dict(date="2026-11-05", implementation_review_correction=True,
            change="Use the parent's already-adopted evaluate_reference strict+repair, not the initial wrapper's strict-only call",
            reason="Three of the fixed10 prior reference videos rely on the existing repair branch; compare using that same fixed quality policy",
            threshold_search=False, new_quality_constants=False, actual_table_model_runs=0,
            actual_deployment_runs=0, note="Scope-only correction before real runtime; no new statistics or model evaluation"),
        input_sha256=sources, gt_read=False, scoring_runs=0, model_calls=0, image_decodes=0,
        training_runs=0, public15_used=False, protected33_used=False, ssh=False)
    destination = EXP / "analysis/probe_scope_v001.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"estimate":report["target_estimate"],"per_video":per_video},ensure_ascii=False))


if __name__ == "__main__":
    main()
