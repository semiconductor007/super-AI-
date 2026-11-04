"""Small synthetic checks for factorized event decoding; no fitting or GT use."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(PACKAGE))
from event_window_v001.model import WindowEventModel
from event_window_v001.selection import select_window_events


def candidate(frame, timestamp):
    return dict(candidate_id=f"synthetic:{frame}", native_frame=frame,
                native_pts_seconds=timestamp, center_observation=dict(x=100.125 + frame, y=50.0625),
                sources=["synthetic"])


def window(index, center, members):
    return dict(window_index=index, window_id=f"synthetic:w{center}",
                center_frame=center, member_rows=members)


def check():
    torch.set_num_threads(2)
    torch.manual_seed(20261103)
    candidates = [candidate(10, .123), candidate(11, .161), candidate(12, .208)]
    windows = [window(0, 11, [2, 0, 1])]
    presence = [[.8, .1, .1]]
    flat = select_window_events(candidates, windows, presence, [[0., 0.]] * 3)
    sharp = select_window_events(candidates, windows, presence, [[-100., 0.], [-100., 0.], [100., 0.]])
    assert len(flat) == len(sharp) == 1
    assert flat[0]["frame_id"] == 10 and sharp[0]["frame_id"] == 12
    assert flat[0]["reward"] == sharp[0]["reward"] == math.log(.8) - math.log(.1)
    assert flat[0]["probabilities"] == sharp[0]["probabilities"] == presence[0]
    for result, row in ((flat[0], candidates[0]), (sharp[0], candidates[2])):
        assert result["pts_seconds"] == row["native_pts_seconds"]
        assert (result["x"], result["y"]) == (row["center_observation"]["x"], row["center_observation"]["y"])
    assert select_window_events(candidates, windows, [[.2, .1, .7]], [[1e6, 0.]] * 3) == []

    # Same native frame: choose higher presence, then earlier center regardless
    # of input window order; a narrower/sharper location has no score privilege.
    duplicated = [window(1, 12, [1]), window(0, 10, [0, 1, 2])]
    location = [[0., 0.], [2., 0.], [0., 0.]]
    result = select_window_events(candidates, duplicated, [[.6, .1, .3], [.8, .1, .1]], location)
    assert len(result) == 1 and result[0]["window_center_frame"] == 10
    tie = select_window_events(candidates, duplicated, [[.8, .1, .1]] * 2, location)
    assert tie[0]["window_center_frame"] == 10

    # The existing 80ms optimizer still runs after localization, rather than
    # suppressing the earliest proposal before comparing complete event scores.
    spaced = [candidate(1, .0), candidate(2, .05), candidate(3, .10)]
    result = select_window_events(spaced, [window(i, i+1, [i]) for i in range(3)],
        [[.6, .1, .3], [.6, .2, .2], [.6, .1, .3]], [[0., 0.]] * 3)
    assert [p["frame_id"] for p in result] == [1, 3]

    model = WindowEventModel()
    sequence, summary = torch.randn(7, 15, 23), torch.randn(7, 44)
    embeddings = model.encode(sequence, summary)
    member_rows = [[0], [1, 2, 3], [3, 4, 5, 6]]
    logits = model.window_logits(embeddings, member_rows)
    manual_pool = torch.stack([torch.cat((embeddings[m].mean(0), embeddings[m].amax(0)))
                               for m in member_rows])
    assert embeddings.shape == (7, 96) and model.location(embeddings).shape == (7, 2)
    assert torch.allclose(logits, model.presence(manual_pool), atol=1e-6, rtol=0)
    assert model.window_logits(embeddings, []).shape == (0, 3)
    # A conditional interval with two admissible frames retains their combined
    # probability mass; presence and both encoder paths receive finite gradient.
    loc = model.location(embeddings)[member_rows[1], 0]
    loss = -torch.log_softmax(logits, -1)[1, 0] - torch.logsumexp(torch.log_softmax(loc, 0)[:2], 0)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    return dict(passed=True, checks=["diffuse_location_does_not_reduce_presence_or_event_reward",
        "presence_gate_independent_of_location_magnitude", "original_native_pts_frame_xy",
        "same_frame_presence_and_center_ties", "existing_final_80ms_selection",
        "actual_member_mean_max_pooling", "finite_factorized_gradient"],
        parameters=sum(p.numel() for p in model.parameters()), training_runs=0,
        real_video_runs=0, scoring_runs=0, ssh_connections=0,
        deployment_weights_created=False,
        cost_scope="Parameter count only; no complete inference FPS measured")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    result = check()
    result["wall_seconds"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result))
