"""Append 12 label-free overlapping-window statistics to sealed geometry rows."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261107_geometry_decision_rethink"
BASE = PREVIOUS / "runs/geometry_inventory_v001"
SPATIAL = ROOT / "experiments/20261104_spatial_event_context/runs/server_spatial_v001/collection_20261104T122136070848Z/extracted/runs/spatial_v001/videos"
OUTPUT = EXP / "runs/consistency_inventory_v001"
FEATURE_PATH = EXP / "versions/v001/participant/pingpang/participant/geometry_consistency_v001/features.py"
sys.path.insert(0, str(FEATURE_PATH.parents[1]))
from geometry_consistency_v001.features import (
    CONSISTENCY_FEATURES, build_frame_evidence, summarize_frame,
)

INPUTS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Input seal mismatch: " + str(path))
    INPUTS[path.relative_to(ROOT).as_posix()] = digest
    return raw


def load(path, expected=None):
    return json.loads(read(path, expected).decode("utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def distribution(values):
    present = [float(v) for v in values if v is not None]
    if not present:
        return {"n": 0, "missing": len(values)}
    return dict(n=len(present), missing=len(values)-len(present),
                **dict(zip(("min", "p25", "median", "p75", "max"),
                           map(float, np.quantile(present, [0, .25, .5, .75, 1])))))


def semantic_check():
    """One focused contract: overlapping estimates under irregular real PTS."""
    times = [0., .017, .061, .09, .12, .157, .20]
    frames = [10, 12, 15, 20, 25, 31, 40]
    xy = [[float(f), float(f+1)] for f in frames]
    windows = []
    for ci, shift in [(2, -.03), (3, 0.), (4, .03)]:
        z = [(-2*(t-.09) if t <= .09 else 3*(t-.09))+shift for t in times]
        windows.append(dict(status="inferred", center_frame_id=frames[ci],
            center_token_index=ci, center_pts_seconds=times[ci], center_xy=xy[ci],
            native_frames=frames, actual_times_seconds=times, native_xy=xy,
            legacy_world_xyz_m=[[.5, 1., h+.02] for h in z], legacy_z_bottom_m=z))
    index = build_frame_evidence(windows)
    values = {f: summarize_frame(r) for f, r in index.items()}
    reverse = {f: summarize_frame(r) for f, r in build_frame_evidence(windows[::-1]).items()}
    assert values == reverse
    center = values[20]
    expected = dict(cross_window_count=3, cross_window_z_median_m=0.,
        cross_window_z_iqr_m=.03, cross_window_z_mad_m=.03,
        cross_window_z_range_m=.06, cross_window_xyz_median_distance_m=.03,
        cross_window_height_sign_agreement=2/3, cross_window_motion_support_count=3,
        cross_window_left_slope_iqr_m_s=0., cross_window_right_slope_iqr_m_s=0.,
        cross_window_slope_change_median_m_s=5., cross_window_valley_fraction=1.)
    assert list(center) == CONSISTENCY_FEATURES
    assert np.allclose(list(center.values()), list(expected.values()), atol=1e-12, rtol=0)
    single = summarize_frame(build_frame_evidence([windows[1]])[20])
    assert single["cross_window_count"] == single["cross_window_motion_support_count"] == 1
    assert single["cross_window_z_median_m"] == 0.
    assert all(single[k] is None for k in CONSISTENCY_FEATURES
               if k not in {"cross_window_count", "cross_window_motion_support_count", "cross_window_z_median_m"})
    endpoint = values[10]
    assert endpoint["cross_window_motion_support_count"] == 0
    assert all(endpoint[k] is None for k in CONSISTENCY_FEATURES[8:])
    return dict(passed=True, purpose="Order invariance, single-window missingness and irregular-PTS slope semantics",
                irregular_pts_seconds=times, native_frame_ids=frames,
                expected_center_features=expected, actual_center_features=center,
                single_window_features=single, endpoint_features=endpoint)


def execute():
    started = time.perf_counter()
    old_seal = load(BASE / "input_seal.json")
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed_data = load(allowed_path, old_seal["inputs"][relative(allowed_path)])
    allowed = set(allowed_data["video_ids"])
    assert allowed_data["role"] == "development" and allowed_data["count"] == len(allowed) == 121
    assert all(isinstance(v, str) and all(c not in v for c in "/\\:") for v in allowed)
    spatial_seal_path = ROOT / "experiments/20261106_streaming_3d_restore/runs/cached_fusion_v002/input_seal.json"
    spatial_seal = load(spatial_seal_path, old_seal["inputs"][relative(spatial_seal_path)])
    assert set(spatial_seal["spatial"]) == allowed
    assert spatial_seal["inputs"][relative(allowed_path)] == sha(allowed_path)
    old_report = load(BASE / "report.json")
    assert old_report["passed"] and not old_report["protected33_used"]
    assert sha(BASE / "input_seal.json") == old_report["outputs"]["input_seal.json"]
    assert old_report["counts"]["all_inferred_windows"] == 7574
    old_schema = load(BASE / "schema.json", old_report["outputs"]["schema.json"])
    assert len(old_schema["geometry_feature_names"]) == 63
    old_rows_path = BASE / "all_inferred_windows.jsonl"
    raw_lines = read(old_rows_path, old_report["outputs"]["all_inferred_windows.jsonl"]).decode("utf-8-sig").splitlines()
    rows = [json.loads(line) for line in raw_lines]
    assert len(rows) == 7574 and all(r["video_id"] in allowed for r in rows)
    assert all(list(r["geometry_features"]) == old_schema["geometry_feature_names"] for r in rows)
    assert all("consistency_features" not in r for r in rows)
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video_id"]].append(r)
    by_key = {(r["video_id"], r["native_frame_id"]): r for r in rows}
    assert len(by_key) == len(rows)
    check = semantic_check()
    save(OUTPUT / "semantic_check.json", check)
    features = {}
    per_video = []
    extraction_seconds = 0.
    token_visits = 0
    spatial_read_seconds = 0.
    for vid in sorted(allowed):
        # Paths are constructed only from the verified development whitelist;
        # no directory walk, 154-video aggregate or protected ID file is opened.
        tick = time.perf_counter()
        evidence_path = SPATIAL / vid / "evidence.json"
        receipt_path = SPATIAL / vid / "receipt.json"
        sealed = spatial_seal["spatial"][vid]
        assert old_seal["inputs"][relative(evidence_path)] == sealed["evidence_sha256"]
        assert old_seal["inputs"][relative(receipt_path)] == sealed["receipt_sha256"]
        receipt = load(receipt_path, sealed["receipt_sha256"])
        evidence = load(evidence_path, sealed["evidence_sha256"])
        assert receipt["video_id"] == evidence["video_id"] == vid
        assert receipt["status"] == "completed" and receipt["evidence_sha256"] == sealed["evidence_sha256"]
        spatial_read_seconds += time.perf_counter()-tick
        inferred = [w for w in evidence["windows"] if w["status"] == "inferred"]
        centers = {w["center_frame_id"]: w for w in inferred}
        assert len(centers) == len(inferred) == len(by_video[vid])
        assert set(centers) == {r["native_frame_id"] for r in by_video[vid]}
        tick = time.perf_counter()
        frame_index = build_frame_evidence(evidence["windows"])
        for r in by_video[vid]:
            f = r["native_frame_id"]
            w, indexed = centers[f], frame_index[f]
            assert r["candidate_id"] == w["candidate_id"]
            assert r["native_pts_seconds"] == indexed["native_pts_seconds"] == w["center_pts_seconds"]
            assert r["native_xy"] == indexed["native_xy"] == w["center_xy"]
            assert r["raw_geometry_evidence"]["legacy_world_xyz_m"] == w["legacy_world_xyz_m"]
            assert r["raw_geometry_evidence"]["legacy_z_bottom_m"] == w["legacy_z_bottom_m"]
            features[(vid, f)] = summarize_frame(indexed)
        elapsed = time.perf_counter()-tick
        extraction_seconds += elapsed
        visits = sum(len(w["native_frames"]) for w in inferred)
        token_visits += visits
        assert sum(len(r["estimates"]) for r in frame_index.values()) == visits
        per_video.append(dict(video_id=vid, inferred_centers=len(inferred),
            indexed_native_frames=len(frame_index), raw_token_visits=visits,
            extraction_seconds=elapsed))
    assert set(features) == set(by_key)
    feature_rows = [features[(r["video_id"], r["native_frame_id"])] for r in rows]
    assert all(list(r) == CONSISTENCY_FEATURES for r in feature_rows)
    assert all(v is None or np.isfinite(v) for r in feature_rows for v in r.values())
    assert all(r["cross_window_count"] >= 1 and r["cross_window_motion_support_count"] >= 1 for r in feature_rows)
    # Preserve every pre-existing JSON field text exactly, including diagnostic
    # labels/scores. Only the independent new namespace is appended.
    output_path = OUTPUT / "all_inferred_windows.jsonl"
    with output_path.open("x", encoding="utf-8", newline="\n") as out:
        for line, row, feature in zip(raw_lines, rows, feature_rows):
            assert line.endswith("}")
            new_line = line[:-1] + ', "consistency_features": ' + json.dumps(feature, allow_nan=False) + "}"
            reconstructed = json.loads(new_line)
            assert reconstructed.pop("consistency_features") == feature and reconstructed == row
            out.write(new_line+"\n")
    identity_fields = old_schema["identity_fields"]
    identity_digest = hashlib.sha256(json.dumps(
        [[r[k] for k in identity_fields] for r in rows], ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    schema = dict(schema="geometry_consistency.inventory.v1", CONSISTENCY_FEATURES=CONSISTENCY_FEATURES,
        consistency_feature_names=CONSISTENCY_FEATURES, consistency_feature_count=12,
        inherited_geometry_feature_names=old_schema["geometry_feature_names"],
        inherited_geometry_feature_count=63, identity_fields=identity_fields,
        feature_namespace="consistency_features", inherited_feature_namespace="geometry_features",
        sources="Every existing inferred lifting window containing the exact same native frame",
        timing="Actual PTS; +/-2 actual observations for left/right slopes; no FPS conversion",
        height_sign="max(count(z>=0),count(z<0))/count; zero belongs to nonnegative; no tolerance/height gate",
        xyz_dispersion="Median Euclidean distance to coordinatewise XYZ medians across windows; not accuracy",
        slope_change="Median of right slope minus left slope across windows with bilateral support",
        valley="left<0<right, z[i]<=z[i-1], z[i]<z[i+1] using two actual observations per side",
        quantiles="Linear interpolation, numpy quantile; MAD is median(abs(z-median(z))) without scaling",
        missingness="Counts are observed integers. One window keeps its bottom median but dispersion/sign statistics are null. Fewer than two motion-supporting windows makes all motion statistics null.",
        extraction_input_contract=["status", "center_frame_id", "center_token_index", "center_pts_seconds", "center_xy", "native_frames", "actual_times_seconds", "native_xy", "legacy_world_xyz_m", "legacy_z_bottom_m"],
        forbidden_inputs=["annotation", "diagnostic_2d", "legacy_outcome", "legacy_gate", "source/video/fold IDs"],
        passthrough="All old fields retain identical values and original per-line text; they are never arguments to the extraction function",
        complexity="One visit per inferred window token to build frame index, then per-center indexed reductions; no center-by-all-window scan",
        interpretation="Correlated overlapping outputs from the same model and observations; robustness proxies, not independent samples or calibrated uncertainty")
    save(OUTPUT / "schema.json", schema)
    save(OUTPUT / "input_seal.json", dict(inputs=INPUTS,
        source_sha256={relative(Path(__file__)): sha(Path(__file__)), relative(FEATURE_PATH): sha(FEATURE_PATH)},
        inherited_input_seal_sha256=sha(BASE / "input_seal.json"),
        original_rows_sha256=sha(old_rows_path), row_identity_sha256=identity_digest,
        verified_spatial_videos=sorted(allowed)))
    outputs = ["all_inferred_windows.jsonl", "schema.json", "input_seal.json", "semantic_check.json"]
    report = dict(schema="geometry_consistency.evidence.v1", passed=True,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        processed_videos=121, videos_with_inferred_windows=sum(bool(v) for v in by_video.values()),
        source_families=len({r["camera_family"] for r in rows}),
        rows=len(rows), inherited_feature_count=63, appended_feature_count=12,
        row_identity_sha256=identity_digest, inherited_fields_exactly_unchanged=True,
        raw_inferred_token_visits=token_visits, raw_inferred_windows=len(rows),
        counts=dict(single_window_centers=sum(r["cross_window_count"] == 1 for r in feature_rows),
            fewer_than_two_motion_supports=sum(r["cross_window_motion_support_count"] < 2 for r in feature_rows)),
        feature_distributions={k: distribution([r[k] for r in feature_rows]) for k in CONSISTENCY_FEATURES},
        per_video=per_video,
        cpu_cost=dict(feature_index_and_summary_seconds=extraction_seconds,
            spatial_read_parse_and_hash_seconds=spatial_read_seconds,
            through_report_seconds=time.perf_counter()-started,
            semantics="One local CPU cache extraction; not inference FPS or runtime deployment timing"),
        label_free_extraction=True, label_dependent_feature_selection=False,
        dedicated_gt_or_supervision_files_opened=False, learned_2d_scores_used=False,
        inherited_label_and_score_fields="Opaque passthrough; never inspected by feature functions or summary grouping",
        source_counts=dict(Counter(r["camera_family"] for r in rows)),
        semantic_check_passed=check["passed"],
        training_runs=0, new_raw3d_forward=0, new_scoring_runs=0, threshold_searches=0,
        public15_used=False, protected33_used=False, mixed66_used=False, ssh=False,
        outputs={name: sha(OUTPUT/name) for name in outputs},
        limitations=["Overlapping windows are correlated, not independent evidence or additional training events.",
            "Shared systematic lifting errors can remain consistent; spread does not measure physical accuracy.",
            "Repeatedly exposed development121 only; no new generalization or event-score claim.",
            "Frame-index extraction uses cached full-video evidence; live streaming latency/memory remains untested."])
    save(OUTPUT / "report.json", report)
    save(EXP / "analysis/consistency_inventory_v001.json", report)
    return report


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve prior consistency inventory")
    OUTPUT.mkdir(parents=True)
    tick = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        python_executable=sys.executable, pid=os.getpid(), completed=False, exit_code=1,
        source_sha256=sha(Path(__file__)))
    try:
        report = execute()
        message = json.dumps({k: report[k] for k in ("passed", "rows", "appended_feature_count", "counts", "cpu_cost")})
        (OUTPUT/"console.log").write_text(message+"\n", encoding="utf-8")
        print(message, flush=True)
        status.update(completed=True, exit_code=0)
    except BaseException:
        status["error"] = traceback.format_exc()
        (OUTPUT/"console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick)
        (OUTPUT/"run_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (OUTPUT/"exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
