"""CPU lifecycle replay with actual 2D weights, cached detections and 3D.

Synthetic RGB is used only for the no-reference path. No video or ball/table/
lifting model forward is performed. This checks the real Solution glue and
does not measure video accuracy, new geometric equivalence or complete FPS.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang"
sys.path.insert(0, str(RUNTIME))
from participant.dense_context_v001.union_solution import Solution as Baseline
from participant.dense_context_v001.union_runtime import Runtime
from participant.event_expert_fusion_v001.solution import DetectorObserver
from participant.streaming_3d_v001.solution import Solution
from participant.streaming_3d_v001.fusion import fuse_result
from participant.streaming_3d_v001.models import PublicModels


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def signature(events):
    return [(e.frame_id, e.x, e.y) if hasattr(e, "frame_id") else
            (e["frame_id"], e["x"], e["y"]) for e in events]


class DetectorReplay:
    def __init__(self, rows):
        self.rows = rows
        self.index = 0

    def reset(self):
        self.index = 0

    def detect(self, *_):
        row = self.rows[self.index]
        self.index += 1
        return row["detection"]


class NoTable(PublicModels):
    def __init__(self):
        # Use the actual adapter/reset interface without loading CUDA models.
        self._counts = dict(table_model_attempts=0, table_model_completed=0)
        self._seconds = dict(table_forward_cuda_sync=0.)

    @property
    def calls(self):
        return self._counts["table_model_completed"]

    def infer_table(self, _):
        self._counts["table_model_attempts"] += 1
        self._counts["table_model_completed"] += 1
        return dict(keypoints_xy=np.zeros((13, 2)).tolist(), visibility=[0]*13, raw_peak=[0.]*13)

    def receipt(self):
        return dict(test_double=True, table_calls=self.calls, lifting_calls=0)


class RecordedRuntime:
    def __init__(self, runtime):
        self.runtime = runtime

    def predict(self, *args, **kwargs):
        self.result = self.runtime.predict(*args, **kwargs)
        return self.result


class CachedSpatial:
    """Only an integration seam; cached geometry is not a new model result."""
    def __init__(self, evidence, count):
        self.evidence, self.count = evidence, count
        self.seen, self.closed = 0, False

    def add_frame(self, frame_id, rgb, observation):
        assert frame_id == self.seen
        if observation is not None:
            assert observation["frame_id"] == frame_id-1
        self.seen += 1

    def finish(self, observations):
        assert self.seen == self.count
        return self.evidence

    def close(self):
        self.closed = True


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = EXP / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "solution_checks_v001")
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    videos = {r["clip_id"]: r for r in read(source / "videos.json")["clips"]}
    ids = ["00_001", "21_004"]
    assert set(ids) <= allowed and set(videos) == allowed
    traces = {vid: [] for vid in ids}
    with (source / "observations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            assert row["video_id"] in allowed
            if row["video_id"] in traces:
                traces[row["video_id"]].append(row)
    weights = RUNTIME / "participant/weights"
    paths = [weights / name for name in ["dense_context_v001/model.pt", "dense_context_v001/normalization.json",
                                        "event_window_v001/model.pt", "event_window_v001/normalization.json"]]
    runtime = Runtime(*paths)
    checks = []
    candidate = Solution()
    candidate.context = SimpleNamespace(input_dir=str(ROOT / "experiments/20261102_research_foundation/cache/native121"),
        output_dir=str(output / "candidate"), info={})
    candidate.spatial_models = NoTable()
    candidate.registration_workers = 2
    candidate.spatial_stream = None
    baseline = Baseline()
    baseline.context = SimpleNamespace(input_dir=candidate.context.input_dir, output_dir=str(output / "baseline"), info={})
    for vid in ids:
        video, trace = videos[vid], traces[vid]
        assert len(trace) == video["frame_count"]
        meta = SimpleNamespace(video_id=vid, path=video["path"], width=video["width"], height=video["height"],
                               n_frames=video["frame_count"], fps=0.)
        rgb = np.zeros((meta.height, meta.width, 3), np.uint8)
        outputs = []
        for subject in (baseline, candidate):
            subject.event_runtime = RecordedRuntime(runtime)
            subject.det = DetectorObserver(DetectorReplay(trace), subject)
            subject.reset(meta)
            # Reuse the validated clock; do not decode a video for this check.
            subject.time_source.file_pts = list(video["pts_seconds"])
            for frame_id, pts in enumerate(video["pts_seconds"]):
                assert subject.process_frame(rgb, dict(frame_id=frame_id, pts=pts, width=meta.width, height=meta.height)) == []
            outputs.append(subject.finish_video(meta))
        exact = signature(outputs[0]) == signature(outputs[1])
        receipt = read(output / "candidate/streaming_3d" / (vid + ".json"))
        assert exact and receipt["fusion_diagnostics"]["exact_2d_fallback"]
        assert receipt["spatial_resources"]["additional_decode_passes"] == 0
        assert candidate.spatial_stream.closed and not candidate.observations
        checks.append(dict(video_id=vid, case="ordinary_missing_3d", passed=True,
                           exact_baseline_output=True, events=len(outputs[1]),
                           table_double_calls=candidate.spatial_models.calls, reset_reused=True))

    vid = ids[0]
    video, trace = videos[vid], traces[vid]
    cache = ROOT / "experiments/20261104_spatial_event_context/runs/server_spatial_v001/collection_20261104T122136070848Z/extracted/runs/spatial_v001/videos" / vid / "evidence.json"
    evidence = read(cache)
    assert evidence["meta"]["media_sha256"] == video["media_sha256"]
    meta = SimpleNamespace(video_id=vid, path=video["path"], width=video["width"], height=video["height"],
                           n_frames=video["frame_count"], fps=0.)
    candidate.event_runtime = RecordedRuntime(runtime)
    candidate.det = DetectorObserver(DetectorReplay(trace), candidate)
    candidate.reset(meta)
    candidate.context.output_dir = str(output / "cached_3d_candidate")
    candidate.time_source.file_pts = list(video["pts_seconds"])
    candidate.spatial_stream = CachedSpatial(evidence, meta.n_frames)
    rgb = np.zeros((meta.height, meta.width, 3), np.uint8)
    for frame_id, pts in enumerate(video["pts_seconds"]):
        candidate.process_frame(rgb, dict(frame_id=frame_id, pts=pts, width=meta.width, height=meta.height))
    actual = candidate.finish_video(meta)
    expected = fuse_result(candidate.event_runtime.result, evidence)
    assert signature(actual) == signature(expected["events"]) and candidate.spatial_stream.closed
    checks.append(dict(video_id=vid, case="cached_real_3d_solution_integration", passed=True,
        actual_2d_weight_loading=True, events=len(actual), three_d_proposals=len(expected["three_d_events"]),
        cached_geometry=True, new_geometry_inference=False))
    result = dict(passed=True, checks=checks, seconds=time.perf_counter()-started,
        complete_solution_replays=5, videos_decoded=0, ball_model_forwards=0, table_model_forwards=0,
        lifting_model_forwards=0, actual_2d_runtime_calls=5, training_runs=0, scoring_runs=0,
        scope="Actual 2D deployment weights and cached detections; synthetic RGB for missing table, existing 3D evidence for joint entry. Not full inference FPS or new accuracy.",
        weight_sha256={p.relative_to(RUNTIME).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (EXP / "analysis/solution_checks_v001.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(passed=True, cases=len(checks), seconds=result["seconds"])))


if __name__ == "__main__":
    main()
