"""CPU contracts: real registration, synthetic RGB, mock public model outputs.

No media, dataset, annotation or trained model is read. The sequential parent
extract_video and streaming implementation consume the same generated pixels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
SOURCE = EXPERIMENT / "versions/v001/participant/pingpang"
sys.path.insert(0, str(SOURCE))

from participant.reference_native_evidence_v001.evidence import extract_video
from participant.reference_native_evidence_v001.vendor.g1.quality import plane
from participant.streaming_3d_v001 import registration_stream
from participant.streaming_3d_v001.perception import StreamingEvidence


class MockPublicModels:
    batch_size = 16

    def __init__(self, width, height, bad_references=()):
        self.width, self.height = width, height
        self.bad_references = set(bad_references)
        self.references, self.lifting_windows = [], []

    def infer_table(self, rgb):
        frame_id = int(rgb[0, 0, 0])
        self.references.append(frame_id)
        xy = plane * [self.width / 4., -self.height / 3.] + [self.width / 2., self.height / 2.]
        visible = np.ones(13, dtype=int)
        visible[[9, 10]] = 0
        if frame_id in self.bad_references:
            visible[:] = 0
        return dict(keypoints_xy=xy.tolist(), visibility=visible.tolist(),
                    raw_peak=np.ones(13).tolist())

    def predict_positions(self, windows, table_xy, visibility, width, height):
        assert (width, height) == (self.width, self.height)
        assert len(visibility) == 13
        self.lifting_windows.extend(windows)
        # Deliberately depend on registered coordinates AND the original times.
        # This detects shape/unit/time drift without loading a learned model.
        return [np.column_stack([np.asarray(w["xy"])[:, 0] / width,
                                 np.asarray(w["xy"])[:, 1] / height,
                                 np.asarray(w["times"]) + .8]) for w in windows]


def fixture(width=640, height=360, count=13):
    rng = np.random.default_rng(6021)
    base = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    frames = []
    for fid in range(count):
        matrix = np.float32([[1, 0, fid * .25], [0, 1, fid * -.125]])
        rgb = cv2.warpAffine(base, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        rgb[0, 0] = [fid, 0, 0]
        frames.append(rgb)
    increments = [.021, .034, .027, .044, .019, .031, .025, .037, .029, .043, .023, .032]
    pts = [1.25]
    for fid in range(1, count):
        pts.append(pts[-1] + increments[(fid-1) % len(increments)])
    obs = [dict(frame_id=fid, pts_seconds=pts[fid], x=width * .5 + fid,
                y=height * .5 - (fid - count/2.) ** 2, conf=.5 if fid == 2 else .95)
           for fid in range(count-1)]
    meta = dict(video_id="synthetic_native", width=width, height=height,
                frame_count=count, media_sha256="0" * 64)
    return meta, pts, obs, frames


def thread_count():
    return sum(t.is_alive() and t.name == "streaming_native_registration"
               for t in threading.enumerate())


def run_stream(meta, pts, obs, frames, *, workers, bad_references=()):
    models = MockPublicModels(meta["width"], meta["height"], bad_references)
    stream = StreamingEvidence(models, meta, pts, workers=workers)
    by_frame = {o["frame_id"]: o for o in obs}
    for fid, rgb in enumerate(frames):
        stream.add_frame(fid, rgb, by_frame.get(fid-1))
    result = stream.finish(obs)
    assert stream.closed and stream.finished and not stream.grays and not stream.references
    assert thread_count() == 0
    assert result["resource_policy"]["additional_decode_passes"] == 0
    assert result["resource_policy"]["retained_reference_rgb_frames"] <= 5
    assert result["stream_metrics"]["maximum_pending"] <= 2 * workers
    assert result["stream_metrics"]["maximum_live_threads"] <= workers
    assert result["stream_metrics"]["worker_threads_joined"]
    assert result["resource_policy"]["per_video_caches_released"]
    json.dumps(result, allow_nan=False)
    return result, models


def main(output):
    started = time.perf_counter()
    checks = []
    # Two aspect ratios exercise both isotropic and anisotropic native matrices.
    for width, height in [(640, 360), (800, 360)]:
        meta, pts, obs, frames = fixture(width, height)
        candidates = [dict(candidate_id=f"{meta['video_id']}:{o['frame_id']}", **o)
                      for o in obs if o["conf"] >= .75]
        mock = MockPublicModels(width, height)
        parent = extract_video(meta=meta, native_pts=pts, observations=obs,
            candidates=candidates,
            frames=[dict(frame_id=f, pts_seconds=pts[f], rgb=rgb) for f, rgb in enumerate(frames)],
            models=mock, reference_policy="repair", pixel_audit=False,
            validate_json=True, registration_workers=1)
        for workers in (1, 16):
            stream, model = run_stream(meta, pts, obs, frames, workers=workers)
            for field in ("reference", "registration", "windows", "counts"):
                assert stream[field] == parent[field], (width, height, workers, field)
            assert model.references == mock.references
            assert stream["stream_metrics"]["reference_available_at_input_frame"] == len(frames)//2
            assert stream["counts"]["inferred_windows"] > 0
            checks.append(dict(name="stream_parent_exact", width=width, height=height,
                workers=workers, inferred_windows=stream["counts"]["inferred_windows"],
                registration_accepted=stream["counts"]["registration_accepted"],
                maximum_pending=stream["stream_metrics"]["maximum_pending"]))
    meta, pts, obs, frames = fixture()
    # Midpoint failure retries the already received quarter reference before 3/4.
    result, model = run_stream(meta, pts, obs, frames, workers=16, bad_references={6})
    assert model.references == [6, 3] and result["reference"]["selected_frame_id"] == 3
    assert result["stream_metrics"]["reference_available_at_input_frame"] == 6
    checks.append(dict(name="fixed_reference_priority", attempts=model.references))
    result, model = run_stream(meta, pts, obs, frames, workers=16, bad_references=set(range(len(frames))))
    assert model.references == [6, 3, 9, 0, 12]
    assert result["reference"]["status"] == "unavailable"
    assert all(w["status"] == "unavailable" and not w["model_available"] for w in result["windows"])
    assert result["counts"]["inferred_windows"] == 0 and not model.lifting_windows
    checks.append(dict(name="ordinary_missing_reference_mask", attempts=model.references,
        windows=len(result["windows"]), note="2D pass-through belongs to the independent fusion/Solution check"))
    result, model = run_stream(meta, pts, [], frames, workers=16)
    assert not model.references and not result["windows"]
    checks.append(dict(name="no_observations_no_model_calls"))
    # Input mapping failure closes the same partially initialized lifecycle.
    stream = StreamingEvidence(MockPublicModels(640, 360), meta, pts)
    try:
        stream.add_frame(0, frames[0], obs[0])
    except ValueError as error:
        assert "minus one" in str(error) and stream.closed and stream.failure
    else:
        raise AssertionError("Padding observation was accepted")
    checks.append(dict(name="native_f_minus_one_guard", failure=stream.failure))
    # A true worker fault must not be converted into ordinary unavailability.
    old_one = registration_stream._NativeKernel.one
    def fail_worker(self, frame_id, image):
        if frame_id != self.kernel.original.reference:
            raise RuntimeError("synthetic worker execution failure")
        return old_one(self, frame_id, image)
    stream = StreamingEvidence(MockPublicModels(640, 360), meta, pts)
    registration_stream._NativeKernel.one = fail_worker
    try:
        try:
            for fid, rgb in enumerate(frames):
                stream.add_frame(fid, rgb, obs[fid-1] if fid else None)
            stream.finish(obs)
        except RuntimeError as error:
            assert str(error) == "synthetic worker execution failure"
        else:
            raise AssertionError("Worker failure was suppressed")
        assert stream.closed and stream.failure and thread_count() == 0
    finally:
        stream.close()
        registration_stream._NativeKernel.one = old_one
    checks.append(dict(name="worker_failure_propagates_and_joins", failure=stream.failure))
    # Explicit abort after partial input must free all low-resolution and RGB caches.
    stream = StreamingEvidence(MockPublicModels(640, 360), meta, pts)
    for fid, rgb in enumerate(frames[:8]):
        stream.add_frame(fid, rgb, obs[fid-1] if fid else None)
    stream.close()
    stream.close()
    assert stream.closed and not stream.grays and not stream.references and thread_count() == 0
    checks.append(dict(name="partial_video_abort_idempotent_cleanup"))
    payload = dict(schema="streaming_3d.perception_checks.v1", status="passed",
        checks=checks, check_count=len(checks), real_public_model_calls=0,
        real_media_reads=0, training_runs=0, server_connections=0,
        boundary="CPU synthetic RGB, real frozen OpenCV registration, mock public table/lifting; not GPU accuracy/FPS",
        environment=dict(python=sys.version, numpy=np.__version__, opencv=cv2.__version__),
        elapsed_seconds=time.perf_counter()-started)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(status=payload["status"], check_count=len(checks),
        elapsed_seconds=payload["elapsed_seconds"], output=str(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "analysis/perception_checks_v001.json")
    main(parser.parse_args().output)
