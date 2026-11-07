"""Small alignment checks using supplied heat tensors, never a model forward."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check():
    decoder = load("component_decoder_check", ROOT / "experiments/20261107_gap_coordinate_frontend/versions/v001/participant/pingpang/participant/ball_components_v001/decoder.py")
    stream = load("channel_stream_check", EXP / "versions/v001/participant/pingpang/participant/ball_channel_probe_v001/stream.py")
    official = load("official_ball_check", ROOT / "experiments/20261102_research_foundation/versions/v001/participant/pingpang/participant/ball_detector.py")
    pts = [0., .031, .077, .12, .24]
    accumulator = stream.ChannelAccumulator(120, 80, pts, decoder.decode)
    rows, padding = [], 0
    for i in range(len(pts)):
        heat = np.zeros((1, 3, 8, 12), np.float32)
        for ch in range(3):
            target = i - 2 + ch
            heat[0, ch, 3, max(0, target) + 2] = .9
        window, complete = accumulator.push(heat, i)
        padding += sum(c["is_padding"] for c in window["channels"])
        rows.extend(complete)
    rows.extend(accumulator.finish())
    assert [r["native_frame"] for r in rows] == list(range(5))
    assert [r["native_pts_seconds"] for r in rows] == pts
    assert [r["averaging_count"] for r in rows] == [3, 3, 3, 2, 1]
    assert padding == 3 and accumulator.peak_pending_frames == 3 and not accumulator.pending
    assert all(r["all_pixel"]["x"] == (r["native_frame"] + 2) * 10 for r in rows)
    assert all(r["maximum_center_disagreement_px"] == 0 for r in rows)
    # A one-frame video can only contribute its already-computed newest channel.
    single = stream.ChannelAccumulator(120, 80, [.19], decoder.decode)
    window, complete = single.push(np.ones((1, 3, 8, 12), np.float32), 0)
    tail = single.finish()
    assert not complete and len(tail) == 1 and tail[0]["available_channels"] == [2]
    assert tail[0]["averaging_count"] == 1 and not single.pending
    # Wrapping the actual detector preserves preprocessing and official ch1.
    captured = []
    fake_heat = np.zeros((1, 3, 288, 512), np.float32)
    fake_heat[0, 1, 20:22, 100:103] = .9
    def infer(array):
        captured.append(array.copy())
        return fake_heat
    detector = official.BallDetector(infer, Path("unused_stub.onnx"))
    rgb = np.full((90, 160, 3), 37, np.uint8)
    output = detector.detect(rgb, 160, 90)
    expected = decoder.decode(fake_heat[0, 1], 160, 90)["all_pixel"]
    assert all(output[k] == expected[k] for k in ("x", "y", "conf"))
    assert captured[0].shape == (1, 9, 288, 512)
    assert np.array_equal(captured[0][0, 6:9], official.BallDetector._normalize(rgb))
    assert np.array_equal(captured[0][0, :3], detector._blank)
    # Memory bound depends on overlapping window width, not video duration.
    bounded = stream.ChannelAccumulator(120, 80, [i * .041 for i in range(500)], decoder.decode)
    total = 0
    for i in range(500):
        _, completed = bounded.push(np.zeros((1, 3, 8, 12), np.float32), i)
        total += len(completed)
        assert len(bounded.pending) <= 2
    total += len(bounded.finish())
    assert total == 500 and bounded.peak_pending_frames == 3
    return dict(passed=True, checks=4, native_nonuniform_pts_and_channel_mapping=True,
        real_tail_without_extra_forward=True, original_detector_preprocess_and_ch1_exact=True,
        duration_independent_heatmap_bound=True, neural_model_forwards=0,
        peak_pending_heatmap_targets=3)


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=2))
