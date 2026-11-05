"""One synthetic contract check, including one optimizer step; no data fit."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.local_context_v001.model import CLASSES, LocalContextModel
from participant.local_context_v001.runtime import Runtime, build_inputs
from participant.event_decision_v001 import normalization, trajectory_features


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(out):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261103)
    model = LocalContextModel()
    x, z = torch.randn(7, 15, 23), torch.randn(7, 44)
    members = [[i] for i in range(7)]
    centers = list(range(7))
    with torch.no_grad():
        old = model.local(x, z)
        embedding = model.encode(x, z)
        direct = model.local_logits(embedding)
        initial = model.candidate_logits(embedding, members, centers)
        initial_probability_difference = float((initial.softmax(-1) - old.softmax(-1)).abs().max())
        initial_logit_difference = float((initial - old).abs().max())
        old_state = {key: value.clone() for key, value in model.local.state_dict().items()}
        old_last = model.context_head[-1].weight.detach().clone()
    model.train()
    optimizer = torch.optim.AdamW(model.context_head.parameters(), lr=.001, weight_decay=.0001)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x, z, members, centers), torch.tensor([0, 1, 2, 0, 1, 2, 0]))
    loss.backward()
    correction_gradient = float(model.context_head[-1].weight.grad.abs().sum())
    gradients_finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.context_head.parameters())
    optimizer.step()
    base_unchanged = all(torch.equal(value, old_state[key]) for key, value in model.local.state_dict().items())
    embeddings = torch.arange(4 * 96, dtype=torch.float32).reshape(4, 96)
    duplicate = model.context_features(embeddings, [[0, 1, 2], [2, 0, 1, 2]], [1, 1])
    padded = model.context_features(embeddings, [[0], [0, 1, 2]], [0, 1])
    with torch.no_grad():
        empty_encode = model.encode(torch.empty((0, 15, 23)), torch.empty((0, 44)))
        empty_logits = model.candidate_logits(empty_encode, [], [])

    pts = [0., .033, .08, .14, .19, .25, .28, .34]
    video = dict(clip_id="synthetic", width=320, height=240, frame_count=len(pts), pts_seconds=pts)
    observations = []
    for fid, t in enumerate(pts):
        native = fid - 1 if fid else None
        detection = None if native is None else dict(x=20. + native, y=100. + native * .25, conf=.95)
        observations.append(dict(video_id="synthetic", input_frame=fid, input_pts_seconds=t,
                                 native_frame=native, native_pts_seconds=pts[native] if native is not None else None,
                                 width=320, height=240, center_is_padding=native is None, detection=detection))
    inputs = build_inputs(video, observations, [])
    pool, sequence, summary, windows, diagnostics = inputs
    fixture = LocalContextModel()
    # Synthetic scores guarantee selected events so native output checks are non-vacuous.
    with torch.no_grad():
        fixture.local.temporal.weight.zero_()
        fixture.local.temporal.bias.copy_(torch.tensor([4., 0., -4.]))
        fixture.local.summary[2].weight.zero_()
        fixture.local.summary[2].bias.copy_(torch.tensor([4., 0., -4.]))
    torch.save(dict(classes=list(CLASSES), model_state_dict=fixture.state_dict()), out / "synthetic_model.pt")
    synthetic_statistics = dict(sequence=normalization.fit_statistics(sequence, "tcn"),
                                summary=trajectory_features.fit_statistics(summary))
    save(out / "synthetic_normalization.json", synthetic_statistics)
    runtime = Runtime(out / "synthetic_model.pt", out / "synthetic_normalization.json")
    result = runtime.predict_from_inputs(*inputs)
    events = result["events"]
    by_frame = {candidate["native_frame"]: candidate for candidate in pool}
    native_output = bool(events) and all(
        event["pts_seconds"] == pts[event["frame_id"]] and
        event["x"] == by_frame[event["frame_id"]]["center_observation"]["x"] and
        event["y"] == by_frame[event["frame_id"]]["center_observation"]["y"] for event in events)
    empty = build_inputs(video, [dict(o, detection=None) for o in observations], [])
    empty_result = runtime.predict_from_inputs(*empty)

    checks = dict(
        total_parameters_22601=sum(p.numel() for p in model.parameters()) == 22601,
        trainable_parameters_9347=sum(p.numel() for p in model.parameters() if p.requires_grad) == 9347,
        zero_residual_exact_local_logits=bool(torch.equal(initial, direct)),
        zero_residual_old_forward_probabilities_within_2e_6=initial_probability_difference <= 2e-6,
        train_keeps_local_eval=not model.local.training and model.context_head.training,
        local_parameters_frozen=all(not p.requires_grad and p.grad is None for p in model.local.parameters()),
        local_parameters_unchanged_after_one_step=base_unchanged,
        correction_receives_finite_gradient=gradients_finite and correction_gradient > 0,
        correction_updated_after_one_step=not torch.equal(old_last, model.context_head[-1].weight),
        identical_member_sets_same_features=bool(torch.equal(duplicate[0], duplicate[1])),
        padding_excluded_from_pooling=bool(torch.equal(padded[0, 96:192], embeddings[0]) and
            torch.equal(padded[0, 192:], embeddings[0]) and
            torch.equal(padded[1, 96:192], embeddings[:3].mean(0)) and
            torch.equal(padded[1, 192:], embeddings[:3].amax(0))),
        empty_model_shapes=empty_encode.shape == (0, 96) and empty_logits.shape == (0, 3),
        empty_runtime_outputs=not empty_result["events"] and not empty_result["expanded_local_events"] and
            empty_result["probabilities"].shape == (0, 3),
        zero_residual_runtime_control_equal=bool(np.array_equal(result["probabilities"], result["expanded_local_probabilities"])) and
            events == result["expanded_local_events"],
        variable_native_pts_and_xy_preserved=native_output and len({round(b-a, 6) for a, b in zip(pts, pts[1:])}) > 1,
        runtime_all_candidates_scored=result["probabilities"].shape == (len(pool), 3) and
            bool(np.isfinite(result["probabilities"]).all()),
        cached_predict_does_not_rebuild_inputs=result["build_inputs_calls"] == 0,
    )
    sources = [Path(__file__)] + list((EXP / "versions/v001/participant/pingpang/participant/local_context_v001").glob("*.py"))
    return dict(passed=all(checks.values()), checks=checks, initial_probability_max_abs_difference=initial_probability_difference,
                initial_logit_max_abs_difference=initial_logit_difference, correction_last_weight_gradient_l1=correction_gradient,
                synthetic_candidates=len(pool), synthetic_selected_events=len(events),
                total_parameters=22601, frozen_parameters=13254, trainable_parameters=9347,
                source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
                mechanism_optimizer_steps=1, real_model_fits=0, real_videos_read=0, scoring_runs=0,
                public15_used=False, protected33_used=False, ssh=False,
                scope="One synthetic mechanism check, not source-held evaluation, deployment validation, or an FPS benchmark")


def main():
    out = EXP / "runs/mechanisms_v001"
    summary = EXP / "analysis/mechanisms_v001.json"
    if out.exists() or summary.exists():
        raise FileExistsError("Preserve previous output")
    out.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv, completed=False, exit_code=1)
    save(out / "run_status.json", status)
    tick = time.perf_counter()
    try:
        report = execute(out)
        save(out / "report.json", report)
        save(summary, report)
        status.update(completed=True, exit_code=0 if report["passed"] else 1)
        message = json.dumps({key: value for key, value in report.items() if key != "source_sha256"}, ensure_ascii=False)
        (out / "console.log").write_text(message + "\n", encoding="utf-8")
        print(message)
    except BaseException:
        status["error"] = traceback.format_exc()
        (out / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick)
        save(out / "run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
