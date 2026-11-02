"""Fixed 121-video PTS equivalence, bounded contracts and sealed-cache replay.

No labels, protected videos, model execution or server access are involved.
Use isolated child processes for ABBA timing; never call it inference FPS.
"""
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import argparse
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FOUNDATION = ROOT.parent / "20261102_research_foundation"
VERSION = ROOT / "versions/pts_v001"
INPUT = FOUNDATION / "cache/native121"
AV_DEPS = Path(r"C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps")
sys.path.append(str(AV_DEPS))
sys.path.insert(0, str(VERSION / "participant/pingpang"))
from participant.native_time import NativeTime
from participant.native_time_parallel import ParallelNativeTime


def load(path): return json.loads(Path(path).read_text("utf-8"))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, doc): Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sources():
    signatures = {
        FOUNDATION / "data/development_videos.json": "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f",
        INPUT / "manifest.json": "5e9a48240e84f5bbde8ed021812a5d05130afa9e4593b1bd46f96747dc4b7ac3",
        INPUT / "native_index.json": "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81",
    }
    for path, expected in signatures.items(): assert sha(path) == expected, str(path)
    allowed = set(load(FOUNDATION / "data/development_videos.json")["video_ids"])
    entries = load(INPUT / "manifest.json")["videos"]
    index = {x["source_video_id"]: x for x in load(INPUT / "native_index.json")["clips"]}
    assert {x["video_id"] for x in entries} == set(index) == allowed
    assert len(entries) == 121 and sum(x["n_frames"] for x in entries) == 19778
    manifest = load(VERSION / "runtime_manifest.json")
    for row in manifest["files"]:
        assert sha(VERSION / "participant" / row["path"]) == row["sha256"]
    assert sum(x["source"] == "unchanged_stage1" for x in manifest["files"]) == 54
    return entries, index


def peak_memory():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in
            ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = ctypes.c_void_p
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    assert query(get_process(), ctypes.byref(counters), counters.cb)
    return {k: int(getattr(counters, k)) for k in ("PeakWorkingSetSize", "WorkingSetSize", "PeakPagefileUsage")}


def benchmark(arm, output):
    import av
    entries, index = sources()
    klass = NativeTime if arm == "baseline" else ParallelNativeTime
    ctx = SimpleNamespace(input_dir=str(INPUT))
    rows = []
    start = time.perf_counter()
    for n, entry in enumerate(entries):
        clock = klass(ctx, SimpleNamespace(**entry))
        clock.resolve({"frame_id": 0, "pts": None})
        expected = index[entry["video_id"]]["pts_seconds"]
        assert clock.file_pts == expected, entry["video_id"]
        rows.append({"video_id": entry["video_id"], "frames": len(expected), "pts_exact": True,
                     "python_pts_bytes": sys.getsizeof(clock.file_pts) + sum(sys.getsizeof(v) for v in clock.file_pts),
                     **clock.receipt()})
        if (n + 1) % 30 == 0: print(arm, n + 1, flush=True)
    elapsed = time.perf_counter() - start
    doc = {"arm": arm, "completed": True, "videos": len(rows), "frames": sum(x["frames"] for x in rows),
           "wall_seconds": elapsed, "index_seconds_sum": sum(x["pts_index_seconds"] for x in rows),
           "memory": peak_memory(), "max_python_pts_bytes": max(x["python_pts_bytes"] for x in rows),
           "pyav": av.__version__, "ffmpeg_libraries": av.library_versions, "python": sys.version,
           "rows": rows, "gpu_or_model_calls": 0, "speed_scope": "local CPU full-video PTS indexing only"}
    dump(output, doc)


def synthetic(directory):
    import av
    import numpy as np
    directory.mkdir()
    # A real H.264 stream with B frames and deliberately irregular frame PTS.
    video = directory / "vfr_bframes.mp4"
    ticks = [0, 40, 80, 120, 180, 220, 260, 320, 360, 400, 480, 520, 560, 600, 680, 720, 760, 840, 880, 920, 960, 1080, 1120, 1160]
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.max_b_frames = 2
        stream.options = {"preset": "medium", "x264-params": "b-adapt=0:bframes=2:keyint=24"}
        for i, tick in enumerate(ticks):
            pixels = np.zeros((64, 96, 3), dtype=np.uint8)
            pixels[:, :, 0] = (i * 11) % 256
            pixels[12:28, (i * 3) % 72:(i * 3) % 72 + 20, 1] = 255
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = tick, Fraction(1, 1000)
            for packet in stream.encode(frame): container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    with av.open(str(video)) as container:
        frames = list(container.decode(video=0))
    expected = [float(f.pts * f.time_base) for f in frames]
    assert any(int(f.pict_type) == 3 for f in frames), "B-frame synthetic stream not achieved"
    assert len({round(b - a, 6) for a, b in zip(expected, expected[1:])}) > 1
    ctx = SimpleNamespace(input_dir=str(directory))
    meta = SimpleNamespace(path=video.name, n_frames=len(expected))
    clocks = [k(ctx, meta) for k in (NativeTime, ParallelNativeTime)]
    for clock in clocks:
        actual = [clock.resolve({"frame_id": i, "pts": None}) for i in range(len(expected))]
        assert actual == expected
    reports = [{"case": "real_h264_vfr_b_frames", "passed": True, "frames": len(expected), "sha256": sha(video),
                "B_frames": sum(int(f.pict_type) == 3 for f in frames), "pts_seconds": expected}]

    # Bad real inputs must retain the baseline exception, not guessed PTS.
    (directory / "bad.mp4").write_bytes(b"not a video")
    for name, count in (("bad.mp4", 24), (video.name, 25), ("absent.mp4", 24)):
        observed = []
        for klass in (NativeTime, ParallelNativeTime):
            try: klass(ctx, SimpleNamespace(path=name, n_frames=count)).resolve({"frame_id": 0, "pts": None})
            except Exception as e: observed.append((type(e).__name__, str(e)))
        assert len(observed) == 2 and observed[0] == observed[1], (name, observed)
        reports.append({"case": name + "_n" + str(count), "passed": True, "exception": observed[0]})

    # Controlled decoded-frame failures/format changes cover cases encoders
    # normalize away. Both classes receive the same frame sequence.
    def frame(pts, **overrides):
        attrs = dict(pts=pts, time_base=Fraction(1, 1000), width=96, height=64, format=SimpleNamespace(name="yuv420p"), is_corrupt=False)
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    sequences = {
        "missing_pts": [frame(0), frame(None)],
        "duplicate_pts": [frame(0), frame(0)],
        "decreasing_pts": [frame(40), frame(0)],
        "missing_timebase": [frame(0), frame(40, time_base=None)],
        "nonfinite_pts": [frame(0), frame(float("inf"))],
        "changed_dimensions": [frame(0), frame(40, width=128)],
        "changed_pixel_format": [frame(0), frame(40, format=SimpleNamespace(name="yuv444p"))],
        "corrupt_flag": [frame(0), frame(40, is_corrupt=True)],
        "normal": [frame(0), frame(40)],
        "unsupported_threads": [frame(0), frame(40)],
        "thread_setup_failure": [frame(0), frame(40)],
    }
    for name, sequence in sequences.items():
        containers = []
        class FakeContainer:
            def __init__(self):
                self.closed = False
                capability = 0 if name == "unsupported_threads" else 0x1000
                class Codec:
                    codec = SimpleNamespace(capabilities=capability)
                    def __setattr__(self, key, value):
                        if name == "thread_setup_failure": raise RuntimeError("unsupported threading API")
                        object.__setattr__(self, key, value)
                self.streams = SimpleNamespace(video=[SimpleNamespace(codec_context=Codec())])
                containers.append(self)
            def __enter__(self): return self
            def __exit__(self, *unused): self.closed = True
            def decode(self, *unused): yield from sequence
        observed = []
        for klass in (NativeTime, ParallelNativeTime):
            with patch.object(av, "open", side_effect=lambda *a, **k: FakeContainer()):
                clock = klass(ctx, SimpleNamespace(path=video.name, n_frames=2))
                try: observed.append(("ok", [clock.resolve({"frame_id": i, "pts": None}) for i in range(2)]))
                except Exception as e: observed.append((type(e).__name__, str(e)))
        assert observed[0] == observed[1], (name, observed)
        assert all(c.closed for c in containers), name
        reports.append({"case": name, "passed": True, "result": observed[0], "containers_opened": len(containers), "all_closed": True})

    # Exact inherited frame-id/explicit timestamps and explicit-to-file switch.
    scenarios = {
        "explicit_only": [{"frame_id": 0, "pts": 0.0}, {"frame_id": 1, "pts": .04}],
        "mixed_matching": [{"frame_id": 0, "pts": expected[0]}, {"frame_id": 1, "pts": None}],
        "mixed_disagree": [{"frame_id": 0, "pts": .001}, {"frame_id": 1, "pts": None}],
        "bool_frame_id": [{"frame_id": False, "pts": 0.0}],
        "skipped_frame_id": [{"frame_id": 1, "pts": 0.0}],
        "bool_pts": [{"frame_id": 0, "pts": True}],
        "explicit_nonfinite": [{"frame_id": 0, "pts": float("nan")}],
    }
    for name, commands in scenarios.items():
        observed = []
        for klass in (NativeTime, ParallelNativeTime):
            clock = klass(ctx, meta)
            try: observed.append(("ok", [clock.resolve(command) for command in commands]))
            except Exception as e: observed.append((type(e).__name__, str(e)))
        assert observed[0] == observed[1], (name, observed)
        reports.append({"case": name, "passed": True, "result": observed[0]})
    return reports


def replay(output):
    entries, index = sources()
    # Real P1 algorithm, but deliberately replace only model class import.
    # Cached detections are injected directly; this is not infrastructure or GPU validation.
    model_stub = ModuleType("participant.ball_detector")
    model_stub.BallDetector = type("UnusedBallDetector", (), {})
    sys.modules[model_stub.__name__] = model_stub
    from core.types import VideoMeta, RunContext
    from participant.p1_entry import Solution as P1
    from participant.p1_pts_parallel import Solution as Optimized
    raw_path = FOUNDATION / "cache/server_native121_evidence_v001/S1/probe_raw_ball.jsonl"
    pred_path = FOUNDATION / "cache/server_native121_evidence_v001/S1/predictions.jsonl"
    assert sha(raw_path) == "24921f813a3b376a937e9d83775fa88798947cd55083f5167caf5bd8e58cad9f"
    assert sha(pred_path) == "f86e186a655086a0fa43776b0b27fe2b11e13d44b2068c28f6b5fc069048cf56"
    raw, expected = defaultdict(list), defaultdict(list)
    allowed = set(index)
    for line in raw_path.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["video_id"] is None: continue
        assert row["video_id"] in allowed
        raw[row["video_id"]].append(row)
    for line in pred_path.read_text("utf-8").splitlines():
        row = json.loads(line)
        assert row["video_id"] in allowed
        expected[row["video_id"]].append({k: row[k] for k in ("frame_id", "x", "y")})
    class Detector:
        def __init__(self, rows): self.rows, self.pos = rows, 0
        def reset(self): self.pos = 0
        def detect(self, *unused):
            row = self.rows[self.pos]
            assert row["input_frame_id"] == self.pos
            self.pos += 1
            return row["detection"]
    a, b = P1(), Optimized()
    reports, predictions = [], []
    for n, entry in enumerate(entries):
        meta = VideoMeta.from_entry(entry)
        vid = meta.video_id
        for solution in (a, b):
            solution.context = RunContext(str(INPUT), str(output), "sealed_cache_only")
            solution.det = Detector(raw[vid])
            solution.reset(meta)
            assert solution.native_pts == {} and solution.time_source.file_pts is None
        outputs = []
        for i, row in enumerate(raw[vid]):
            frame = {"video_id": vid, "frame_id": i, "pts": None, "width": meta.width, "height": meta.height}
            left, right = ([v.to_dict() for v in s.process_frame(None, frame)] for s in (a, b))
            assert left == right, (vid, i)
            outputs.extend(left)
        left, right = ([v.to_dict() for v in s.finish_video(meta)] for s in (a, b))
        assert left == right and a.emission_history == b.emission_history
        outputs.extend(left)
        assert outputs == expected[vid], vid
        assert a.time_source.values == b.time_source.values == index[vid]["pts_seconds"]
        predictions.extend({"video_id": vid, **row} for row in outputs)
        reports.append({"video_id": vid, "frames": len(raw[vid]), "events": len(outputs), "each_process_and_finish_exact": True})
        if (n + 1) % 30 == 0: print("cache replay", n + 1, flush=True)
    (output / "predictions.jsonl").write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in predictions), encoding="utf-8")
    return {"videos": len(reports), "frames_each_arm": sum(x["frames"] for x in reports), "events_each_arm": len(predictions),
            "rows": reports, "model_calls": 0, "GPU_calls": 0, "both_receive_pts_none": True,
            "scope": "real algorithm plus sealed detector cache; no live model prepare", "reset_reuse_and_finish_each_video": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=["baseline", "parallel"])
    a = p.parse_args()
    if a.arm:
        benchmark(a.arm, a.output)
        return
    a.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    result = {"started_utc": started, "completed": False, "command": sys.argv, "source_sha256": sha(Path(__file__)), "runtime_manifest_sha256": sha(VERSION / "runtime_manifest.json")}
    dump(a.output / "run_status.json", result)
    try:
        sources()
        result["synthetic_contracts"] = synthetic(a.output / "synthetic")
        dump(a.output / "contracts.json", result["synthetic_contracts"])
        for number, arm in enumerate(("baseline", "parallel", "parallel", "baseline")):
            name = f"timing_{number}_{arm}"
            command = [sys.executable, "-B", str(Path(__file__)), "--arm", arm, "--output", str(a.output / (name + ".json"))]
            with (a.output / (name + ".log")).open("w", encoding="utf-8") as log:
                run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True)
            assert run.returncode == 0, name
            print(name, "passed", flush=True)
        result["cache_replay"] = replay(a.output)
        result["completed"] = True
        result["exit_code"] = 0
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["exit_code"] = 1
        raise
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        dump(a.output / "run_status.json", result)


if __name__ == "__main__": main()
