"""Narrow synthetic interface checks; no videos, labels, scoring or fitting."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP/"versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(PACKAGE))
from table_guard_v001 import prior
from table_guard_v001.runtime import TableGuardMixin
from table_guard_v001.sampling import Samples, nearest_frames


def require(value, message):
    if not value:
        raise AssertionError(message)


def exercise_sampling():
    cases = {
        "25fps": [i/25 for i in range(51)],
        "30fps_offset": [7.3+i/30 for i in range(61)],
        "60fps": [i/60 for i in range(121)],
        "variable": [2.0, 2.11, 2.37, 2.59, 2.83, 3.09, 3.6],
        "exact_tie": [0.0, .46, .50, .94, .98, 1.1],
        "within_tolerance_tie": [0.0, .46, .4999999999995, .94, .9799999999995, 1.1],
        "after_tolerance": [0.0, .46, .499999999998, .94, .979999999998, 1.1],
        "short_eof": [9.0, 9.1, 9.2],
        "single_frame": [3.0],
    }
    result = {}
    for name, pts in cases.items():
        expected = nearest_frames(pts)
        modes = {}
        for indexed in (False, True):
            samples = Samples()
            for fid, at in enumerate(pts):
                rgb = np.full((24, 36, 3), fid % 251, dtype=np.uint8)
                samples.consume(rgb, fid, at, pts if indexed else None)
                rgb[:] = 255  # Cached data must not retain the decoder's buffer.
            require([s["frame_id"] for s in samples.slots] == expected, (name, indexed, expected))
            require(all(int(s["rgb"][0, 0, 0]) == s["frame_id"] % 251 for s in samples.slots), "RGB ownership")
            require(samples.peak_cache_bytes <= 3*320*320*3, "RGB memory bound")
            require(all(s["rgb"].shape == (320, 320, 3) and s["rgb"].dtype == np.uint8
                        for s in samples.slots), "RGB format")
            if indexed:
                require(samples.resize_calls == len(set(expected)), "Indexed path resized unrelated frames")
            modes["indexed" if indexed else "online"] = samples.receipt()
        result[name] = modes
    require(result["exact_tie"]["online"]["sample_frames"] == [0, 1, 3], "Early tie rule")
    require(result["within_tolerance_tie"]["online"]["sample_frames"] == [0, 1, 3], "Epsilon tie rule")
    require(result["after_tolerance"]["online"]["sample_frames"] == [0, 2, 4], "Nearest beyond tolerance")
    return result


@dataclass
class Event:
    frame_id: int
    x: float
    y: float
    extra: str = "preserve this field"


class FakeDetector:
    def __init__(self):
        self.calls = 0
        self.mode = "usable"
        self.info = dict(weights_sha256="synthetic")

    def predict(self, samples, width, height):
        self.calls += 1
        if self.mode == "raise":
            raise RuntimeError("synthetic model failure")
        observations = [dict(box=[50., 50., 150., 150.], score=.9) for _ in samples]
        if self.mode == "missing":
            observations[0]["box"] = []
        elif self.mode == "weak":
            observations[0]["score"] = .49
        elif self.mode == "disagree":
            observations[0]["box"] = [200., 200., 300., 300.]
        return observations, dict(forward_calls=1, image_count=3)


class Parent:
    def reset(self, meta):
        import time
        self.native_pts = {}
        self.time_source = SimpleNamespace(file_pts=None)
        self.video_started = time.perf_counter()
        self.parent_called = False

    def process_frame(self, rgb, meta):
        self.native_pts[meta["frame_id"]] = meta["pts"]
        return []

    def finish_video(self, meta):
        self.parent_called = True
        return self.events


class Wrapped(TableGuardMixin, Parent):
    table_parent = "synthetic_parent"


def exercise_lifecycle():
    detector = FakeDetector()
    instance = Wrapped()
    instance.table_detector = detector
    instance.table_config = prior.Config()
    kept, outside = Event(0, 100., 100.), Event(1, 310., 310.)
    summary = {}
    # Use this test's own workspace directory; the platform temp directory may
    # have a different write policy from the interpreter's inherited profile.
    with tempfile.TemporaryDirectory(prefix="table_guard_check_", dir=EXP/"code") as output:
        require(Path(output).resolve().is_relative_to((EXP/"code").resolve()), "Temporary output escaped test directory")
        instance.context = SimpleNamespace(output_dir=output)
        for mode in ("usable", "missing", "weak", "disagree", "long", "single", "raise"):
            pts = [i/25 for i in range(26)]
            if mode == "long":
                pts = [float(i) for i in range(12)]
            elif mode == "single":
                pts = [0.0]
            meta = SimpleNamespace(video_id=mode, n_frames=len(pts), width=320, height=320)
            instance.reset(meta)
            instance.events = [kept, outside]
            detector.mode = mode
            before = detector.calls
            instance.time_source.file_pts = pts
            for fid, at in enumerate(pts):
                returned = instance.process_frame(np.zeros((24, 36, 3), np.uint8),
                                                 dict(frame_id=fid, pts=at))
                require(returned == [], "Parent incremental return changed")
            try:
                result = instance.finish_video(meta)
            except RuntimeError as exc:
                require(mode == "raise" and str(exc) == "synthetic model failure", "Unexpected failure")
            else:
                require(mode != "raise", "Model failure was hidden")
                require(result == ([kept] if mode == "usable" else [kept, outside]), "Fallback changed output")
                require(all(any(e is source for source in instance.events) for e in result), "Object not preserved")
                require(all(e.extra == "preserve this field" for e in result), "Additional field not preserved")
                receipt = json.loads((Path(output)/"table_guard_v001/synthetic_parent"/(mode+".json")).read_text())
                summary[mode] = dict(forward_calls=detector.calls-before,
                    prior_reason=receipt["decision"]["prior"]["reason"],
                    output_count=len(result), sampling=receipt["sampling"])
                require(receipt["cost"]["forward_calls"] == (0 if mode in ("long", "single") else 1), "Forward count")
                if mode == "long":
                    require(receipt["sampling"]["resize_calls"] == 0, "Known long video sampled RGB")
            require(instance.parent_called, "Complete parent did not finish first")
            require(all(s is None for s in instance.table_samples.slots), "Cache not released at EOF/error")
            require(instance.table_detector is detector, "Resident model changed between videos")
        samples = Samples()
        for fid in range(12):
            samples.consume(np.zeros((12, 12, 3), np.uint8), fid, float(fid))
        require(samples.long_video and all(s is None for s in samples.slots), "Online long video cache not released")
    return summary


def check_real_model(weights):
    from table_guard_v001.model import TableDetector
    detector = TableDetector(weights, device="cpu")
    samples = [dict(rgb=np.full((320, 320, 3), 20+i*90, np.uint8), frame_id=i,
                    pts_seconds=i*.48, target_relative_seconds=i*.48) for i in range(3)]
    observations, cost = detector.predict(samples, 1920, 1080)
    require(len(observations) == 3 and cost["forward_calls"] == 1, "Real batch interface")
    json.dumps(observations, allow_nan=False)
    return dict(model=detector.info, cost=cost, synthetic_image_only=True, no_quality_claim=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, help="Optional new JSON receipt; refuses to overwrite")
    args = parser.parse_args()
    source = ROOT/"experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/e06_v001/prior.py"
    copy = PACKAGE/"table_guard_v001/prior.py"
    require(source.read_bytes() == copy.read_bytes(), "Frozen prior changed")
    result = dict(schema="table_guard_interface_check.v1", status="passed",
        prior_sha256=hashlib.sha256(copy.read_bytes()).hexdigest(),
        sampling=exercise_sampling(), lifecycle=exercise_lifecycle(),
        real_model=check_real_model(args.weights) if args.weights else None,
        scope="Synthetic interface checks only; no videos, labels, event scoring or fitting")
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
        print(json.dumps(dict(status=result["status"], receipt=str(args.output),
                              scope=result["scope"]), ensure_ascii=False))
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
