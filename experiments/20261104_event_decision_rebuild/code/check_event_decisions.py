"""Run the existing synthetic candidate/loss/selection checks; emit one JSON."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
EXPERIMENT = Path(__file__).resolve().parents[1]
RUNTIME = EXPERIMENT / "versions/v001/participant/pingpang"
sys.path.insert(0, str(RUNTIME))
from participant.event_decision_v001.candidates import build_pool
from participant.event_decision_v001.selection import select_events


def synthetic(pts, *, width=2000, height=1000, missing=(), low=(), triangle=None):
    video = dict(clip_id="synthetic", width=width, height=height,
                 frame_count=len(pts), pts_seconds=pts)
    observations = []
    for input_frame, timestamp in enumerate(pts):
        frame = input_frame - 1
        if triangle is None:
            x, y = 100 + 100 * pts[frame], 300.
        else:
            x = 100. * width / 1920
            y = (200. + triangle * abs(frame % 12 - 6)) * height / 1080
        detection = None if frame in missing else dict(x=x, y=y, conf=.5 if frame in low else .9)
        observations.append(dict(video_id="synthetic", input_frame=input_frame,
            input_pts_seconds=timestamp, native_frame=frame if input_frame else None,
            native_pts_seconds=pts[frame] if input_frame else None,
            center_is_padding=input_frame == 0, width=width, height=height, detection=detection))

    def anchor(frame):
        return dict(candidate_id=f"synthetic:{frame}", video_id="synthetic",
            native_frame=frame, native_pts_seconds=pts[frame], width=width, height=height,
            center_observation=dict(input_frame=frame + 1, **observations[frame + 1]["detection"]),
            availability=dict(phase="synthetic"))
    return video, observations, anchor


def check_candidates():
    pts = [0., .02, .055, .07, .095, .12, .14, .16, .185, .205, .24, .36, .38, .405, .44, .46]
    video, observations, anchor = synthetic(pts, missing=(3,), low=(8,))
    original = [anchor(f) for f in (2, 4, 7, 8, 10)]
    external = anchor(12)
    external.update(sources=["geometry_native"], source_evidence={"geometry_native": {"source": "synthetic"}})
    before = copy.deepcopy((video, observations, original, external))
    pool, diagnostic = build_pool(video, observations, original, [external])
    by_frame = {row["native_frame"]: row for row in pool}
    assert diagnostic["e03_candidates"] == 0
    assert all(frame in by_frame for frame in (2, 4, 7, 8, 10, 12))
    assert all(2 in by_frame[f]["support_anchor_frames"] for f in (0, 1))
    assert 2 not in by_frame[4]["support_anchor_frames"] and 4 not in by_frame[2]["support_anchor_frames"]
    assert 7 not in by_frame[9]["support_anchor_frames"] and by_frame[8]["support_anchor_frames"] == []
    assert all(8 not in row["support_anchor_frames"] for row in pool)
    assert 10 not in by_frame[11]["support_anchor_frames"]
    assert by_frame[14]["support_anchor_frames"] == [12] and by_frame[14]["native_pts_seconds"] == .44
    assert by_frame[14]["source_evidence"]["localization_support"]["anchor_sources"]["12"] == ["geometry_native"]
    assert (video, observations, original, external) == before
    fabricated = copy.deepcopy(external)
    fabricated["center_observation"]["x"] += 1
    try:
        build_pool(video, observations, original, [fabricated])
    except ValueError:
        pass
    else:
        raise AssertionError("Fabricated external coordinate accepted")

    results = []
    sizes = [(1920, 1080), (1280, 720), (960, 540)]
    for width, height in sizes:
        video, observations, anchor = synthetic([i * .04 for i in range(28)],
                                                width=width, height=height, triangle=7.)
        original = [anchor(2), anchor(4)]
        before = copy.deepcopy((video, observations, original))
        pool, diagnostic = build_pool(video, observations, original)
        assert (video, observations, original) == before
        for row in pool:
            frame = row["native_frame"]
            assert row["center_observation"] == dict(input_frame=frame + 1, **observations[frame + 1]["detection"])
        assert diagnostic["e03_reference_canvas"] == [1920, 1080]
        assert diagnostic["raw_observation_coordinates_unchanged"]
        raw = [row["frame_id"] for row in diagnostic["e03"]["candidates"]]
        selected = [row["frame_id"] for row in diagnostic["e03"]["selected"]]
        frames = [row["native_frame"] for row in pool]
        assert set(raw) - set(selected) and set(raw) | {2, 4} <= set(frames)
        results.append((raw, [row["score"] for row in diagnostic["e03"]["candidates"]], frames, selected))
    assert all(row[0] == results[0][0] and row[2] == results[0][2] for row in results)
    maximum = max(abs(a - b) for row in results for a, b in zip(row[1], results[0][1]))
    assert maximum < 1e-10
    return dict(passed=True, irregular_pts_missing_low_confidence_and_gap=True,
        external_coordinate_identity=True, original_anchors_preserved=True,
        sizes=sizes, e03_raw_frames=results[0][0], ignored_e03_selected_frames=results[0][3],
        maximum_scale_score_difference=maximum, native_xy_and_inputs_unchanged=True)


def check_selection():
    rng = random.Random(42)
    maximum = 0.
    for _ in range(200):
        count, timestamp, candidates, probabilities = rng.randint(1, 11), 0., [], []
        for frame in range(count):
            timestamp += rng.uniform(.004, .09)
            candidates.append(dict(candidate_id=f"synthetic:{frame}", native_frame=frame,
                native_pts_seconds=timestamp, center_observation=dict(x=frame, y=1), sources=["synthetic"]))
            values = [rng.uniform(.01, 1) for _ in range(3)]
            probabilities.append([v / sum(values) for v in values])
        actual = sum(row["reward"] for row in select_events(candidates, probabilities))
        eligible = [i for i, p in enumerate(probabilities) if p[0] > max(p[1:])]
        optimum = 0.
        for bits in range(1 << len(eligible)):
            subset = [eligible[j] for j in range(len(eligible)) if bits >> j & 1]
            if any(candidates[b]["native_pts_seconds"] - candidates[a]["native_pts_seconds"] < .08 - 1e-12
                   for a, b in zip(subset, subset[1:])):
                continue
            gain = sum(math.log(probabilities[i][0]) - math.log(max(probabilities[i][1:])) for i in subset)
            optimum = max(optimum, gain)
        maximum = max(maximum, abs(actual - optimum))
        assert abs(actual - optimum) < 1e-10
    return dict(passed=True, exhaustive_cases=200, irregular_native_pts=True, maximum_reward_error=maximum)


def check_exact_one():
    import torch
    from participant.event_decision_v001.model import event_interval_nll
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(42)
    maximum = 0.
    for count in range(1, 9):
        for event_class in (0, 1):
            logp = torch.randn((count, 3), dtype=torch.float64, generator=generator).log_softmax(1)
            actual = event_interval_nll(logp, list(range(count)), event_class)
            probabilities = logp.exp()
            legal = sum(probabilities[k, event_class] * torch.prod(probabilities[[j for j in range(count) if j != k], 2])
                        for k in range(count))
            error = abs(float(actual + legal.log()))
            maximum = max(maximum, error)
            assert error < 1e-12
    return dict(passed=True, enumerated_assignments_cases=16, maximum_nll_error=maximum)


if __name__ == "__main__":
    checks = dict(candidates=check_candidates(), selection=check_selection(), exact_one=check_exact_one())
    sources = [Path(__file__)] + [RUNTIME / "participant/event_decision_v001" / name
                for name in ("candidates.py", "e03_events.py", "model.py", "selection.py")]
    print(json.dumps(dict(passed=True, checks=checks, gt_read=False, training_runs=0,
        source_sha256={str(path.relative_to(EXPERIMENT)).replace("\\", "/"):
                       hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}),
        ensure_ascii=False, allow_nan=False))
