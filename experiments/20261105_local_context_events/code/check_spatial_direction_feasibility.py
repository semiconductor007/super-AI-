"""Join saved121 table geometry to saved dense-union matching; no new inference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SPATIAL = ROOT / "experiments/20261104_spatial_event_context"
DENSE = ROOT / "experiments/20261105_coverage_aware_events"
FEATURE_SOURCE = SPATIAL / "versions/v001/participant/pingpang/participant/spatial_event_context_v001/features.py"
MANIFEST = SPATIAL / "runs/dataset_v001/manifest.json"
INDEX = DENSE / "runs/dataset_v001/index.jsonl"
SCORED = DENSE / "runs/lofo_v001/evaluation/window_dense_union/strict.json"
ALLOW = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
GROUPS = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/metadata/video_groups.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(rows):
    return dict(candidates=len(rows), videos=len({r["video_id"] for r in rows}),
                reference_available=sum(r["reference_available"] for r in rows),
                registration_available=sum(r["registration_available"] for r in rows),
                table_projection_available=sum(r["projection_available"] for r in rows),
                geometry_state=dict(Counter(r["geometry_state"] for r in rows)),
                reference_branch=dict(Counter(r["reference_branch"] for r in rows)),
                reference_identity_rows=sum(r["reference_identity"] for r in rows))


def main():
    started = time.perf_counter()
    run = EXP / "runs/spatial_direction_feasibility_v001"
    run.mkdir(parents=True, exist_ok=False)
    inputs = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
              for p in (Path(__file__), FEATURE_SOURCE, MANIFEST, INDEX, SCORED, ALLOW, GROUPS)}
    allowed = set(read(ALLOW)["video_ids"])
    groups = read(GROUPS)
    assert len(allowed) == 121 and set(groups) == allowed
    rows = [json.loads(line) for line in INDEX.read_text(encoding="utf-8-sig").splitlines() if line]
    assert len(rows) == 17028 and {r["video_id"] for r in rows} <= allowed
    scored = read(SCORED)
    assert {k: scored["metrics_on_evaluable_regions"][k] for k in ("tp", "fp", "fn")} == dict(tp=580, fp=136, fn=100)
    manifest = read(MANIFEST)
    evidence_root = Path(manifest["evidence_root"])
    batch_path = evidence_root / "batch_status.json"
    assert sha(batch_path) == manifest["evidence_sha256"]["batch_status.json"]
    batch = read(batch_path)
    assert batch["completed"] and batch["exit_code"] == 0
    assert {r["video_id"] for r in batch["videos"]} == allowed
    spec = importlib.util.spec_from_file_location("existing_table_geometry", FEATURE_SOURCE)
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video_id"]].append(row)
    joined, videos, timing = {}, {}, Counter()
    evidence_hashes = {}
    for video in sorted(allowed):
        path = evidence_root / "videos" / video / "evidence.json"
        digest = sha(path)
        assert digest == manifest["evidence_sha256"][str(path.relative_to(evidence_root))]
        evidence_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = digest
        evidence = read(path)
        assert evidence["video_id"] == video
        spatial = feature.SpatialEvidence(evidence)
        assert set(spatial.windows) == {r["candidate_id"] for r in by_video[video]}
        timing.update(evidence["timing_seconds"])
        for candidate in by_video[video]:
            frame = candidate["native_frame"]
            window = spatial.windows[candidate["candidate_id"]]
            xy = [candidate["center_observation"][k] for k in ("x", "y")]
            assert window["center_frame_id"] == frame and window["center_xy"] == xy
            assert window["center_pts_seconds"] == candidate["native_pts_seconds"]
            registration = spatial.registrations.get(frame)
            registered = registration is not None and registration["status"] == "accepted"
            if registration is not None:
                assert registration["pts_seconds"] == candidate["native_pts_seconds"]
            state = "missing_reference" if not spatial.reference_available else "missing_registration"
            margin = None
            if spatial.reference_available and registered:
                in_reference = feature._project(feature._matrix(registration["H_source_to_reference"]), xy)
                on_plane = feature._project(spatial.inverse_plane, in_reference) if in_reference is not None else None
                state = "projection_at_horizon" if on_plane is None else "inside_table_plane"
                if on_plane is not None:
                    u, v = on_plane / [feature.TABLE_HALF_LENGTH_M, feature.TABLE_HALF_WIDTH_M]
                    margin = float(min(1 - abs(u), 1 - abs(v)))
                    if margin < 0:
                        state = "outside_table_plane"
            joined[(video, frame)] = dict(video_id=video, camera_family=groups[video],
                reference_available=spatial.reference_available, registration_available=registered,
                projection_available=margin is not None, geometry_state=state,
                reference_branch=spatial.reference["branch"] if spatial.reference_available else "unavailable",
                reference_identity=bool(registered and registration.get("reason") == "reference_identity"),
                table_ray_edge_margin=margin)
        videos[video] = dict(source=groups[video], has_reference=spatial.reference_available,
                            **summarize([joined[(video, r["native_frame"])] for r in by_video[video]]))
    outcomes = []
    for result in scored["event_outcomes"]:
        key = result["clip_id"], result["native_frame_id"]
        assert key in joined
        outcomes.append(dict(joined[key], assessment=result["assessment"]))
    assessments = sorted({r["assessment"] for r in outcomes})
    outcome_summary = {kind: summarize([r for r in outcomes if r["assessment"] == kind]) for kind in assessments}
    families = {}
    for family in sorted(set(groups.values())):
        family_videos = [v for v in allowed if groups[v] == family]
        families[family] = dict(videos=len(family_videos),
            reference_videos=sum(videos[v]["has_reference"] for v in family_videos),
            candidates=summarize([r for r in joined.values() if r["camera_family"] == family]),
            output_assessments={kind: summarize([r for r in outcomes
                if r["camera_family"] == family and r["assessment"] == kind]) for kind in assessments})
    report = dict(schema="saved121_table_geometry_direction_feasibility.v1",
        completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
        scope="Existing17028 candidates and prior dense+window763 outputs; cached pure table projection only",
        fixed_geometry_definition="Existing table_ray_edge_margin=min(1-abs(u),1-abs(v)); outside iff<0, no fitted threshold",
        available_fields=dict(table=[n for n in feature.FEATURE_NAMES[:9]],
            lifting_not_used=list(feature.FEATURE_NAMES[9:]), per_video=["reference attempts and chosen frame", "plane-to-image homography", "reference geometry support/residual quality"],
            per_frame=["source-to-reference registration homography", "registration status/reason/quality", "native time/XY"]),
        candidates=summarize(list(joined.values())), reference_videos=sum(v["has_reference"] for v in videos.values()),
        prior_output_metrics=scored["metrics_on_evaluable_regions"], output_assessments=outcome_summary,
        per_source=families, per_video=videos,
        existing_collection_seconds=dict(timing), existing_model_counts=batch["model_count_delta"],
        cost_interpretation={
            "table_reference":"Existing table-reference phase includes table inference and geometry acceptance; not total new-runtime overhead",
            "registration":"Separate expensive image alignment; current table-plane projection depends on it away from the selected reference frame",
            "decode_validate_and_cache":"Combined image preparation/audit cost; not wholly intrinsic to lightweight table-only inference",
            "lifting":"Not used by these table statistics; omitting lifting alone does not remove registration cost",
            "new_images_now":"No new image decoding or inference needed to reuse this cached121 evidence",
            "deployment":"Unseen videos need table evidence; reusing a single reference without registration requires a separately justified camera-motion strategy, not validated here"},
        interpretation_limits=[
            "Plane ray intersection is not measured ballXYZ; outside may reflect a ball above the table or geometric error, not confirmed non-contact",
            "Existing TP/FP labels are saved one-to-one matches; no model or geometry cause is inferred from labels",
            "This join does not measure a filtered detector score, causal module gain, or future full-pipelineFPS",
            "Public pretrained table assets were used by the original collection; restricted oldE06 weights are not used",
            "Four source groups lacked table evidence in the original collection; absence must preserve the2D path"],
        input_sha256=inputs, evidence_sha256=evidence_hashes,
        new_model_calls=0, new_image_decodes=0, new_registration_calls=0, training_runs=0,
        scoring_runs=0, threshold_searches=0, public15_used=False, protected33_used=False, ssh=False)
    output = EXP / "analysis/spatial_direction_feasibility_v001.json"
    save(output, report)
    save(run / "run_status.json", dict(completed=True, exit_code=0, output=str(output.relative_to(ROOT)), output_sha256=sha(output), source_sha256=sha(Path(__file__))))
    (run / "exit_code.txt").write_text("0\n", encoding="utf-8")
    print(json.dumps({"reference_videos":report["reference_videos"], "candidates":report["candidates"],
                      "outcomes":outcome_summary,"timing":dict(timing)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
