"""Replay the full Solution lifecycle with cached detectors and injected evidence.

No labels, media decode, model loads, model calls, fitting or server connection.
The event Runtime is a spy, so this proves integration identity, not accuracy/FPS.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE_ROOT = EXP / "versions/v001/participant/pingpang"
OFFICIAL_ROOT = ROOT / "experiments/20261103_heads_runtime_and_3d/versions/heads_runtime_v001/participant/pingpang"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
PARENT = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_evaluation_v001/parent/predictions.json"
sys.path[:0] = [str(PACKAGE_ROOT), str(OFFICIAL_ROOT)]
import participant
if str(PACKAGE_ROOT / "participant") not in participant.__path__:
    participant.__path__.insert(0, str(PACKAGE_ROOT / "participant"))
from core.types import RunContext, VideoMeta
from participant.event_expert_fusion_v001 import solution as module


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(path, key, allowed):
    rows = read(path) if path.suffix == ".json" else [json.loads(line) for line in
        path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = defaultdict(list)
    for row in rows:
        if row[key] not in allowed:
            raise ValueError("Cached row outside authorized development121")
        result[row[key]].append(row)
    return result


class CachedDetector:
    def __init__(self, rows):
        self.rows = rows

    def reset(self):
        self.position = 0

    def detect(self, image, width, height):
        row = self.rows[self.position]
        assert row["input_frame"] == self.position
        self.position += 1
        return row["detection"]


class RuntimeSpy:
    def __init__(self, owner, video, observations, originals, expected):
        self.owner, self.video = owner, video
        self.observations, self.originals, self.expected = observations, originals, expected
        self.calls = 0

    def predict(self, video, observations, originals, evidence, emitted):
        self.calls += 1
        assert video == {k: self.video[k] for k in (
            "clip_id", "width", "height", "frame_count", "media_sha256", "pts_seconds")}
        assert observations == self.observations
        assert originals == self.originals
        assert emitted == {row["native_frame_id"] for row in self.expected}
        parent = [dict(frame_id=p.frame_id, x=p.x, y=p.y) for p in self.owner.parent_events]
        assert parent == [dict(frame_id=p["native_frame_id"], x=p["x"], y=p["y"]) for p in self.expected]
        assert evidence["reference"]["status"] == "unavailable"
        # Deliberately forward parent points as a fixture, not learned predictions.
        return dict(events=parent, candidates=originals)


class CaptureProof(module.Solution):
    def _extract_spatial_evidence(self, video, observations, centers, path):
        expected = [dict(frame_id=o["native_frame"], pts_seconds=o["native_pts_seconds"],
            **o["detection"]) for o in self.observations
            if not o["center_is_padding"] and o["detection"] is not None]
        assert observations == expected
        assert centers == [dict(candidate_id=f"{video['clip_id']}:{o['frame_id']}", **o)
                           for o in expected if o["conf"] >= .75]
        self.dense_count = len(centers)
        return dict(reference=dict(status="unavailable"), windows=[], timing_seconds={},
                    resource_policy=dict(test_fixture=True), image_identity=dict(rgb_sequence_sha256=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(allowed_path)["video_ids"])
    videos = {v["clip_id"]: v for v in read(RESERVOIR / "videos.json")["clips"]}
    assert len(allowed) == 121 and set(videos) == allowed
    observations = grouped(RESERVOIR / "observations.jsonl", "video_id", allowed)
    originals = grouped(RESERVOIR / "candidates.jsonl", "video_id", allowed)
    expected = grouped(PARENT, "clip_id", allowed)
    owner = CaptureProof()
    owner.context = RunContext(input_dir="unused-original-media-root", output_dir=str(args.output), decoder="fixture")
    counts = dict(videos=0, observations=0, precooldown=0, parent_outputs=0, dense_centers=0)
    for vid in sorted(videos):
        video = videos[vid]
        owner.det = module.DetectorObserver(CachedDetector(observations[vid]), owner)
        meta = VideoMeta(video_id=vid, path=video["path"], angle="fixture", fps=0,
            width=video["width"], height=video["height"], n_frames=video["frame_count"])
        owner.reset(meta)
        spy = RuntimeSpy(owner, video, observations[vid], originals[vid], expected[vid])
        owner.event_runtime = spy
        for fid, pts in enumerate(video["pts_seconds"]):
            result = owner.process_frame(None, dict(video_id=vid, frame_id=fid, pts=pts,
                width=video["width"], height=video["height"]))
            assert result == []
        with patch.object(module, "media_sha256", return_value=video["media_sha256"]):
            events = owner.finish_video(meta)
        assert spy.calls == 1
        assert [e.to_dict() for e in events] == [dict(frame_id=p["native_frame_id"], x=p["x"], y=p["y"]) for p in expected[vid]]
        assert not owner.observations and not owner.parent_events and not owner.qualifying_candidates
        counts["videos"] += 1
        counts["observations"] += video["frame_count"]
        counts["precooldown"] += len(originals[vid])
        counts["parent_outputs"] += len(events)
        counts["dense_centers"] += owner.dense_count
    assert counts == dict(videos=121, observations=19778, precooldown=921, parent_outputs=799, dense_centers=17028)
    files = [allowed_path, RESERVOIR / "videos.json", RESERVOIR / "observations.jsonl",
             RESERVOIR / "candidates.jsonl", PARENT, Path(module.__file__), Path(__file__)]
    report = dict(completed=True, exit_code=0, utc=datetime.now(timezone.utc).isoformat(),
        counts=counts, exact_observations=True, exact_precooldown_candidates_and_availability=True,
        exact_parent_output_frames_xy=True, exact_native_pts=True, no_process_frame_release=True,
        eof_landing_fields_verified=True, state_cleared_after_each_video=True,
        full_models_loaded=0, media_decodes=0, training_runs=0, ssh_connections=0,
        labels_read=False, public15_used=False, protected33_used=False,
        wall_seconds=time.perf_counter()-start,
        scope="Cached-detector full lifecycle with injected unavailable spatial evidence and Runtime spy; no accuracy or complete FPS claim",
        input_source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
