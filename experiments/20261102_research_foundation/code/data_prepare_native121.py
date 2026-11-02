"""Restore 121 authorized original MP4s and independently verify native PTS.

No resampling, frame duplication, synthetic FPS, label import into runtime,
training, or model inference. Official manifest integer FPS is descriptive;
the actual native PTS and rational average rate are retained separately.
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import math
from pathlib import Path
import statistics
import sys
import zipfile

from data_inventory import allowed_records, load, save, sha, SPLIT_SHA, ARCHIVE_SHA


def prepare(workspace, output, report, av_root=None):
    if av_root:
        sys.path.append(str(av_root))
    import av
    workspace, output, report = map(Path, (workspace, output, report))
    exp = Path(__file__).resolve().parents[1]
    if output.exists() or report.exists():
        raise FileExistsError("Use a new input and receipt destination")
    split_path = workspace / "experiments/20261016_event_verifier/analysis/split.json"
    if sha(split_path) != SPLIT_SHA:
        raise ValueError("Original split changed")
    split = load(split_path)
    allowed = set(load(exp / "data/development_videos.json")["video_ids"])
    protected = set(load(exp / "data/protected_videos.json")["video_ids"])
    if allowed != set(split["train"] + split["development"]) or protected != set(split["confirmation"]):
        raise ValueError("Current policy/source split mismatch")
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    inventory_path = exp / "analysis/data_inventory_v002.json"
    inventory = load(inventory_path)
    assets = {r["video_id"]: r for r in inventory["development_assets"]}
    assert set(assets) == allowed
    archive = workspace / "官方乒乓球数据_20261011/01_官方原版训练集_154段.zip"
    prepared_path = workspace / "experiments/20261016_event_verifier/prepared/dataset.json"
    if sha(archive) != ARCHIVE_SHA or sha(prepared_path) != inventory["prepared_sha256"]:
        raise ValueError("Immutable source identity changed")
    expected = allowed_records(prepared_path, allowed, protected, allowed | protected)
    (output / "videos").mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone(timedelta(hours=8))).isoformat()
    clips, manifest, audit_rows = [], [], []
    with zipfile.ZipFile(archive) as z:
        for number, vid in enumerate(sorted(allowed), 1):
            if vid not in allowed or vid in protected:
                raise ValueError("Protected ID refused before extraction")
            asset, old = assets[vid], expected[vid]
            raw = z.read(asset["source_zip_member"])
            digest = hashlib.sha256(raw).hexdigest()
            if digest != asset["source_sha256"]:
                raise ValueError("Source member changed: " + vid)
            path = output / "videos" / (vid + ".mp4")
            with path.open("xb") as f:
                f.write(raw)
            if sha(path) != digest:
                raise ValueError("Restored bytes differ: " + vid)
            pts = []
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_count = 2
                rate = stream.average_rate
                width, height = stream.width, stream.height
                for frame in container.decode(stream):
                    if frame.pts is None or frame.time_base is None:
                        raise ValueError("Missing actual PTS: " + vid)
                    t = float(frame.pts * frame.time_base)
                    if not math.isfinite(t) or (pts and t <= pts[-1]):
                        raise ValueError("Invalid actual PTS: " + vid)
                    pts.append(t)
            if len(pts) != asset["native_frames"] or (width, height) != (asset["width"], asset["height"]):
                raise ValueError("Decoded shape/count mismatch: " + vid)
            if len(pts) != len(old["native_times"]):
                raise ValueError("Old PTS count mismatch: " + vid)
            pts_error = max(abs(a - b) for a, b in zip(pts, old["native_times"]))
            if pts_error > 1e-8:
                raise ValueError("Actual source PTS changed: " + vid)
            intervals = [b - a for a, b in zip(pts, pts[1:])]
            median = statistics.median(intervals)
            gaps = [dict(before_frame_id=i, after_frame_id=i + 1,
                         before_pts_seconds=pts[i], after_pts_seconds=pts[i + 1],
                         delta_seconds=dt, at_final_transition=i == len(pts) - 2)
                    for i, dt in enumerate(intervals) if dt > median * 1.5 + 1e-8]
            relative = "videos/" + vid + ".mp4"
            fps = max(1, int(round(float(rate))))
            manifest.append(dict(video_id=vid, path=relative, angle="unknown", fps=fps,
                                 width=width, height=height, n_frames=len(pts)))
            clips.append(dict(clip_id=vid, source_video_id=vid, original_role=asset["previous_role"],
                              camera_family=asset["family"], path=relative,
                              width=width, height=height, frame_count=len(pts),
                              pts_seconds=pts, media_sha256=digest, native_average_rate=str(rate),
                              source_pts_gaps=gaps))
            audit_rows.append(dict(video_id=vid, decoded_frames=len(pts),
                source_zip_member=asset["source_zip_member"], media_sha256=digest,
                verified_restored_bytes=path.stat().st_size, actual_pts_vs_legacy_max_abs_error=pts_error,
                median_delta_seconds=median, minimum_delta_seconds=min(intervals),
                maximum_delta_seconds=max(intervals), source_pts_gaps=gaps,
                old_25hz_segment_count=len(old["continuous_segments"]),
                old_25hz_segment_bounds=[[s[0], s[-1]] for s in old["continuous_segments"]],
                old_invalid_grid_frames=sum(not m["valid"] for m in old["mapping"])))
            print(f"verified {number}/121 {vid}: {len(pts)} native frames", flush=True)
    source_map_path = workspace / "experiments/20261026_pipeline_generalization_refactor/cache/native15/source_map.json"
    native15 = load(source_map_path)["videos"]
    correspondence = []
    by_id = {r["clip_id"]: r for r in clips}
    for n in native15:
        vid = n["source_video_id"]
        assert vid in allowed and vid not in protected
        row = by_id[vid]
        assert row["media_sha256"] == n["sha256"] and row["frame_count"] == n["native_frames"]
        assert row["pts_seconds"] == n["pts_seconds"]
        correspondence.append(dict(native15_id=n["clip_id"], source_video_id=vid,
                                   original_video_bytes_identical=True, all_native_frames_retained=True))
    save(output / "manifest.json", dict(videos=manifest))
    save(output / "native_index.json", dict(schema="native121-original-input.v1",
        purpose="121 allowed development originals; no resampling; actual PyAV PTS; not independent evaluation",
        gap_diagnostic_policy="delta > 1.5 * per-video median delta + 1e-8; diagnostic only, no frame removal or runtime reset policy",
        clips=clips))
    summary = dict(videos=len(clips), frames=sum(c["frame_count"] for c in clips),
        families=len({c["camera_family"] for c in clips}),
        bytes=sum(r["verified_restored_bytes"] for r in audit_rows),
        videos_with_diagnostic_pts_gaps=sum(bool(r["source_pts_gaps"]) for r in audit_rows),
        diagnostic_pts_gaps=sum(len(r["source_pts_gaps"]) for r in audit_rows),
        diagnostic_gaps_at_final_transition=sum(g["at_final_transition"] for r in audit_rows for g in r["source_pts_gaps"]),
        diagnostic_gaps_inside_video=sum(not g["at_final_transition"] for r in audit_rows for g in r["source_pts_gaps"]),
        maximum_native_delta_seconds=max(r["maximum_delta_seconds"] for r in audit_rows),
        old_25hz_segments=sum(r["old_25hz_segment_count"] for r in audit_rows),
        old_multisegment_videos=sum(r["old_25hz_segment_count"] > 1 for r in audit_rows),
        old_split_without_diagnostic_native_gap=[r["video_id"] for r in audit_rows if r["old_25hz_segment_count"] > 1 and not r["source_pts_gaps"]],
        native15_originals_verified=len(correspondence), protected_payloads_opened=0,
        actual_pts_vs_legacy_max_abs_error=max(r["actual_pts_vs_legacy_max_abs_error"] for r in audit_rows))
    receipt = dict(schema=1, status="passed", started_at=start,
        finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        executor="Codex stage1_data local CPU asset verification", python=sys.version,
        pyav_version=av.__version__, source_archive_sha256=ARCHIVE_SHA,
        source_split_sha256=SPLIT_SHA, inventory_sha256=sha(inventory_path),
        development_policy_sha256=sha(exp / "data/development_videos.json"),
        protected_policy_sha256=sha(exp / "data/protected_videos.json"),
        native15_source_map_sha256=sha(source_map_path), script_sha256=sha(__file__),
        manifest_sha256=sha(output / "manifest.json"), native_index_sha256=sha(output / "native_index.json"),
        source_bytes_preserved=True, video_transcoding=False, frame_sampling=False,
        model_inference_runs=0, training_runs=0, ssh_connections=0,
        integer_manifest_fps_policy="Nearest integer of actual container average only for official metadata schema; native PTS stay exact and no FPS admission condition is imposed.",
        summary=summary, videos=audit_rows, native15_correspondence=correspondence,
        conclusion="Use 121 original MP4s intact for a faithful S0/P1 baseline. Do not split by historical 25Hz sampling gaps. Report source-tail-gap diagnostics separately; this does not prove all semantic scene cuts absent or algorithms robust to gaps.")
    save(report, receipt)
    print("COMPLETE", summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--av-root")
    a = p.parse_args()
    prepare(a.workspace, a.output, a.report, a.av_root)
