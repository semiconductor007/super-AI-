"""CPU-only fake-parent contract check; no real model import or forward."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT/"versions/v001/participant/pingpang/participant/engine_input_probe_v001.py"
MARKER = RuntimeError("original parent error")


class FakeDetector:
    def __init__(self):
        self._infer = self.infer
        self.seen = []
        self.reset()

    def reset(self):
        self.buf = [np.zeros((3, 2, 3), np.float32)]*2

    def infer(self, value):
        assert value is self.argument
        self.seen.append(hashlib.sha256(value.tobytes()).hexdigest())
        self.output = value[:, [0, 3, 6]].copy()
        return self.output

    def detect(self, rgb, width, height):
        self.buf = (self.buf+[rgb.transpose(2, 0, 1).astype(np.float32)])[-3:]
        self.argument = np.concatenate(self.buf, axis=0)[None]
        before = self.argument.copy()
        output = self._infer(self.argument)
        assert output is self.output
        assert np.array_equal(self.argument, before)
        return output


class FakeParent:
    def prepare(self, context):
        self.lifecycle = ["prepare"]
        self.context = context
        self.det = SimpleNamespace(detector=FakeDetector())
        self.det.detector.detect(np.zeros((2, 3, 3), np.uint8), 3, 2)
        self.prepare_result = object()
        return self.prepare_result

    def reset(self, meta):
        self.lifecycle.append(("reset", meta.video_id))
        self.det.detector.reset()
        self.reset_result = object()
        return self.reset_result

    def process_frame(self, rgb, meta):
        if meta["frame_id"] == -1:
            raise MARKER
        assert rgb is self.expected_rgb and meta is self.expected_meta
        self.lifecycle.append(("frame", meta["frame_id"]))
        self.det.detector.detect(rgb, 3, 2)
        self.frame_result = [object()]
        return self.frame_result

    def finish_video(self, meta):
        self.lifecycle.append(("finish", meta.video_id))
        self.finish_result = [object()]
        return self.finish_result


module_name = "participant.table_guard_v001.masked_solution"
fake_module = ModuleType(module_name)
fake_module.Solution = FakeParent
sys.modules[module_name] = fake_module
sys.modules["torch"] = SimpleNamespace(get_num_threads=lambda: 2, get_num_interop_threads=lambda: 1)
sys.modules["cv2"] = SimpleNamespace(getNumThreads=lambda: 3, useOptimized=lambda: True)
spec = importlib.util.spec_from_file_location("participant.engine_input_probe_v001", PROBE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

with tempfile.TemporaryDirectory(prefix="fake_probe_", dir=ROOT) as folder:
    assert Path(folder).resolve().is_relative_to(ROOT.resolve())
    subject, baseline = probe.Solution(), FakeParent()
    context = SimpleNamespace(output_dir=folder, info={})
    assert subject.prepare(context) is subject.prepare_result
    baseline.prepare(SimpleNamespace(output_dir=folder, info={}))
    assert len(subject.det.detector.seen) == 1  # One original warmup, not captured.
    assert not list(Path(folder).rglob("*.npy"))
    clips = {**probe.CENTERS, "unselected_public": 3}
    for video_id, center in clips.items():
        meta = SimpleNamespace(video_id=video_id, n_frames=center+3)
        assert subject.reset(meta) is subject.reset_result
        baseline.reset(meta)
        for fid in range(meta.n_frames):
            rgb = np.full((2, 3, 3), fid, np.uint8)
            before = rgb.copy()
            frame_meta = {"frame_id": fid, "width": 3, "height": 2, "pts": fid/25}
            for solution in (subject, baseline):
                solution.expected_rgb, solution.expected_meta = rgb, frame_meta
                assert solution.process_frame(rgb, frame_meta) is solution.frame_result
            assert np.array_equal(rgb, before)
            assert frame_meta == {"frame_id": fid, "width": 3, "height": 2, "pts": fid/25}
        assert subject.finish_video(meta) is subject.finish_result
        baseline.finish_video(meta)
        if video_id in probe.CENTERS:
            out = Path(folder)/"diagnostics/engine_input_probe_v001"
            receipt = json.loads((out/f"{video_id}.json").read_text(encoding="utf-8"))
            assert receipt["complete"] and len(receipt["rgb"]) == 3
            record = receipt["model_calls"][0]
            assert record["input_frame"] == center+1
            assert record["triplet_frames"] == [center-1, center, center+1]
            value = np.load(out/f"{video_id}_input.npy", allow_pickle=False)
            assert value[0, [0, 3, 6], 0, 0].tolist() == [center-1, center, center+1]
            for row in receipt["rgb"]:
                array = np.full((2, 3, 3), row["frame_id"], np.uint8)
                assert hashlib.sha256(array.tobytes()).hexdigest() == row["sha256"]
                assert "file" not in row
            for row in [record["model_input"], record["model_output"]]:
                array = np.load(out/row["file"], allow_pickle=False)
                assert hashlib.sha256(array.tobytes()).hexdigest() == row["sha256"]
    assert subject.lifecycle == baseline.lifecycle
    assert subject.det.detector.seen == baseline.det.detector.seen
    assert len(list(Path(folder).rglob("*.npy"))) == 8
    assert len(list(Path(folder).rglob("*.json"))) == 4
    try:
        subject.process_frame(np.zeros((2, 3, 3), np.uint8), {"frame_id": -1})
    except RuntimeError as error:
        assert error is MARKER and subject._probe_active_frame is None
    else:
        raise AssertionError("Parent error did not propagate")
    print(json.dumps(dict(status="passed", scope="CPU fake parent and fake detector only",
        video_lifecycles=len(clips), selected_triplets=4, saved_arrays=8,
        input_output_identity=True, values_and_metadata_unchanged=True,
        warmup_and_call_counts_unchanged=True, lifecycle_and_exception_preserved=True,
        real_model_forwards=0, score_runs=0, training_runs=0), indent=2))
