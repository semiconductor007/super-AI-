"""Focused cancellation and inherited-algorithm proof; no model execution."""
from pathlib import Path
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(r"C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps")
sys.path.insert(0, str(ROOT / "versions/pts_v001/participant/pingpang"))
import av
from participant.native_time_parallel import ParallelNativeTime

opened = []
class Container:
    def __init__(self):
        self.closed = False
        self.streams = SimpleNamespace(video=[SimpleNamespace(codec_context=SimpleNamespace(codec=SimpleNamespace(capabilities=0x1000)))])
        opened.append(self)
    def __enter__(self): return self
    def __exit__(self, *unused): self.closed = True
    def decode(self, *unused):
        raise KeyboardInterrupt("synthetic cancellation")
        yield

video = ROOT.parent / "20261102_research_foundation/cache/native121/videos/00_001.mp4"
clock = ParallelNativeTime(SimpleNamespace(input_dir=str(video.parent)), SimpleNamespace(path=video.name, n_frames=193))
with patch.object(av, "open", side_effect=lambda *a, **k: Container()):
    try:
        clock.resolve({"frame_id": 0, "pts": None})
    except KeyboardInterrupt as e:
        assert str(e) == "synthetic cancellation"
    else:
        raise AssertionError("Cancellation was swallowed")
assert len(opened) == 1 and opened[0].closed and clock.file_pts is None

stub = ModuleType("participant.ball_detector")
stub.BallDetector = type("UnusedBallDetector", (), {})
sys.modules[stub.__name__] = stub
from participant.p1_entry import Solution as Original
from participant.p1_pts_parallel import Solution as Candidate
methods = ("prepare", "process_frame", "finish_video", "_emit", "_fallback_window")
for method in methods: assert getattr(Original, method) is getattr(Candidate, method)
report = {"completed": True, "cancellation_propagates": True, "cancelled_container_closed": True,
          "no_fallback_after_cancellation": True, "identical_inherited_methods": list(methods), "model_calls": 0}
Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))
