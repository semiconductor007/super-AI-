"""CPU-only coordinate/time tests plus allowed native10 evidence replay; no GT."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.spatial_event_context_v001 import (
    FEATURE_NAMES, FEATURE_UNITS, SpatialEvidence, extract_spatial, source_features, nominate_3d)

CACHE = WORK / "experiments/20261103_heads_runtime_and_3d/runs/server_reference_v001/collection_20261103T073039079656Z/extracted/runs/reference_compare_v001/arms/repair/videos"
IDS = ("00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapping(row):
    return {n: (v, m) for n, v, m in zip(row["names"], row["values"], row["masks"])}


def fixture():
    times = [.0, .03, .07, .12, .16]
    xy = [230., 120.]
    candidate = dict(candidate_id="synthetic:2", video_id="synthetic", native_frame=2,
        native_pts_seconds=times[2], center_observation=dict(input_frame=3, x=xy[0], y=xy[1], conf=.9),
        sources=["p1_precooldown", "e03_R12"])
    # Source->reference translates by (20,-10), then plane->reference uses
    # (100 px/m,200 px/m) and origin (250,110), putting center on table center.
    reference = dict(frame_id=4, branch="strict", geometry=dict(usable=True,
        H_plane_to_image=[[100., 0., 250.], [0., 200., 110.], [0., 0., 1.]],
        extra_ids=[2, 3, 11, 12], extra_residuals_px=[1., 2., 3., 4.], limit_px=10.))
    window = dict(candidate_id="synthetic:2", center_frame_id=2, center_pts_seconds=times[2], center_xy=xy,
        native_frames=list(range(5)), actual_times_seconds=times, native_xy=[xy[:] for _ in times],
        raw_xyz_m=[[0., 0., h] for h in [1.1, .9, .8, .95, 1.2]], center_token_index=2,
        status="inferred", model_available=True)
    evidence = dict(video_id="synthetic", meta=dict(width=640, height=360),
        reference=dict(status="available", selected_frame_id=4, attempts=[reference]),
        registration=[dict(frame_id=i, pts_seconds=t, status="accepted", reason="registration_pass",
            H_source_to_reference=[[1., 0., 20.], [0., 1., -10.], [0., 0., 1.]],
            stats=dict(holdout_median_px=1.)) for i, t in enumerate(times)], windows=[window])
    video = dict(clip_id="synthetic", width=640, height=360, frame_count=6, pts_seconds=times + [.2])
    obs = [dict(center_is_padding=False, native_frame=i, native_pts_seconds=t,
                input_frame=i + 1, detection=dict(x=xy[0], y=xy[1], conf=.9)) for i, t in enumerate(times)]
    return candidate, evidence, video, obs


def synthetic_checks():
    candidate, evidence, video, obs = fixture()
    result = mapping(extract_spatial(candidate, evidence))
    assert result["table_ray_u"] == (0., 1) and result["table_ray_v"] == (0., 1)
    assert result["table_ray_edge_margin"] == (1., 1)
    assert abs(result["model_bottom_center_m"][0] - .02) < 1e-12
    assert result["model_pre_slope_mps"][0] < 0 < result["model_post_slope_mps"][0]
    scales = []
    for sx, sy in [(1., 1.), (.5, .5), (2., .75)]:
        c, e = deepcopy(candidate), deepcopy(evidence)
        scale = np.diag([sx, sy, 1.])
        c["center_observation"].update(x=c["center_observation"]["x"] * sx, y=c["center_observation"]["y"] * sy)
        e["meta"] = dict(width=640 * sx, height=360 * sy)
        geo = e["reference"]["attempts"][0]["geometry"]
        geo["H_plane_to_image"] = (scale @ np.array(geo["H_plane_to_image"])).tolist()
        for r in e["registration"]:
            r["H_source_to_reference"] = (scale @ np.array(r["H_source_to_reference"]) @ np.linalg.inv(scale)).tolist()
        e["windows"][0]["center_xy"] = [230 * sx, 120 * sy]
        e["windows"][0]["native_xy"] = [[230 * sx, 120 * sy] for _ in range(5)]
        m = mapping(extract_spatial(c, e))
        assert all(abs(m[k][0] - result[k][0]) < 1e-12 for k in ("table_ray_u", "table_ray_v", "table_ray_edge_margin"))
        scales.append([sx, sy])
    e = deepcopy(evidence)
    e["windows"][0]["status"] = "unavailable"
    m = mapping(extract_spatial(candidate, e))
    assert m["table_ray_edge_margin"] == (1., 1) and m["model_bottom_center_m"] == (0., 0)
    e = deepcopy(evidence)
    e["registration"][2]["status"] = "unavailable"
    m = mapping(extract_spatial(candidate, e))
    assert m["table_ray_edge_margin"] == (0., 0)
    # Explicit discontinuity immediately before center masks the pre-slope;
    # right side and current height remain available, with no interpolation.
    e = deepcopy(evidence)
    e["windows"][0]["actual_times_seconds"][:2] = [-.1, -.02]
    m = mapping(extract_spatial(candidate, e))
    assert m["model_pre_slope_mps"] == (0., 0) and m["model_post_slope_mps"][1] == 1
    assert m["model_window_has_large_gap"] == (1., 1)
    assert m["model_bottom_center_m"][1] == 1 and m["model_center_valley_depth_m"][1] == 0
    sources = source_features(candidate)
    assert sources["values"] == [1., 0., 1., 0., 0.] and sources["masks"][1] == 0
    assert source_features(candidate, p1_emitted=True)["values"][1] == 1.
    nominated, diagnostic = nominate_3d(video, obs, evidence)
    assert len(nominated) == 1 and nominated[0]["center_observation"] == candidate["center_observation"]
    assert nominated[0]["native_pts_seconds"] == candidate["native_pts_seconds"]
    e = deepcopy(evidence)
    e["windows"][0]["raw_xyz_m"][1][2] = .7
    assert not nominate_3d(video, obs, e)[0]
    e = deepcopy(evidence)
    e["windows"][0]["native_frames"][0] = -1
    assert not nominate_3d(video, obs, e)[0]
    e = deepcopy(evidence)
    e["windows"][0]["actual_times_seconds"][0] = -.1
    assert not nominate_3d(video, obs, e)[0]
    return dict(coordinate_scales=scales, table_survives_lifting_failure=True,
        table_requires_registration=True, gaps_do_not_create_slopes=True,
        source_unknown_emission_masked=True, independent_3d_preserves_observed_center=True,
        independent_3d_rejects_nonvalley_discontinuity_and_large_gap=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing check result")
    start = time.perf_counter()
    synthetic = synthetic_checks()
    totals = Counter()
    videos = []
    for vid in IDS:
        path = CACHE / vid / "evidence.json"
        evidence = json.loads(path.read_text(encoding="utf-8"))
        index = SpatialEvidence(evidence)
        counts = Counter()
        for w in evidence["windows"]:
            candidate = dict(candidate_id=w["candidate_id"], native_frame=w["center_frame_id"],
                native_pts_seconds=w["center_pts_seconds"], center_observation=dict(x=w["center_xy"][0], y=w["center_xy"][1]))
            row = index.extract(candidate)
            assert row["names"] == list(FEATURE_NAMES) and len(row["masks"]) == len(FEATURE_NAMES)
            assert all(np.isfinite(row["values"])) and all(v == 0 for v, m in zip(row["values"], row["masks"]) if not m)
            m = mapping(row)
            counts["rows"] += 1
            counts["table_projection_available"] += m["table_ray_u"][1]
            counts["model_computed"] += int(m["model_computed"][0])
            counts["model_both_slopes_available"] += int(m["model_pre_slope_mps"][1] and m["model_post_slope_mps"][1])
            counts["large_gap_windows"] += int(m["model_window_has_large_gap"][0])
        totals.update(counts)
        videos.append(dict(video_id=vid, evidence_path=path.relative_to(WORK).as_posix(),
                           evidence_sha256=digest(path), counts=dict(counts)))
    assert totals["rows"] == 143
    report = dict(schema="spatial_event_feature_checks.v1", completed=True,
        finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start,
        synthetic=synthetic, feature_names=list(FEATURE_NAMES), feature_units=list(FEATURE_UNITS),
        totals=dict(totals), videos=videos, GT_read=False, training_runs=0, model_runs=0,
        score_computed=False, protected33_read=False,
        source_sha256={p.relative_to(WORK).as_posix(): digest(p) for p in sorted(
            (EXP / "versions/v001/participant/pingpang/participant/spatial_event_context_v001").glob("*.py"))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(completed=True, totals=dict(totals), wall_seconds=report["wall_seconds"])))


if __name__ == "__main__":
    main()
