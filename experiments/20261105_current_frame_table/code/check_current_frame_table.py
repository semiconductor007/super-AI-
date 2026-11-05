"""One synthetic lifecycle check, with actual preprocessing and Gaussian decoding."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / "experiments/20261105_coverage_aware_events/runs/packet_v001/fresh_unpack/version/participant/pingpang"))
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.current_frame_table_v001 import solution as probe
from participant.current_frame_table_v001.models import gaussian_decoder
from participant.reference_native_evidence_v001.vendor.public_preprocess import prepare_table_tensor
from participant.reference_native_evidence_v001.vendor.g1.quality import plane


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ball(frame):
    return dict(x=115. if frame == 6 else 60.+frame, y=40.+frame*.1, conf=.95)


def event(frame, pts):
    observed = ball(frame)
    return dict(frame_id=frame, pts_seconds=pts[frame], x=observed["x"], y=observed["y"],
                candidate_id=f"synthetic:{frame}", probabilities=[.8, .1, .1], sources=["synthetic"])


class MockTable:
    resolution = (40, 30)

    def __init__(self, *args, **kwargs):
        self.fail = False
        self.reset_video_counters()

    def reset_video_counters(self):
        self.calls = []
        self.counts = dict(model_attempts=0, model_completed=0, frames_attempted=0, frames_completed=0)

    def receipt(self):
        return dict(table_sha256="synthetic-no-weights", table_resolution=list(self.resolution), batch_size=4,
                    counts=dict(self.counts), timing_seconds=dict(prepare_and_transfer=0., forward_cuda_sync=0., decode_cpu=0.))

    def infer_batch(self, images, width, height):
        assert 1 <= len(images) <= 4
        assert (width, height) == (120, 90)
        markers = [int(image[0, 0, 0])-10 for image in images]
        self.calls.append(markers)
        self.counts["model_attempts"] += 1
        self.counts["frames_attempted"] += len(images)
        if self.fail:
            raise RuntimeError("synthetic table execution failure")
        rows = []
        for marker in markers:
            points = plane * [20., 20.] + [60., 40.]
            visible = [1]*13
            peaks = [1.]*13
            if marker == 2:
                visible[0], peaks[0] = 0, .01
            if marker == 4:
                points[8, 0] += 5.  # Existing repair can reject this extra point without moving corners.
            rows.append(dict(keypoints_xy=points.tolist(), visibility=visible, raw_peak=peaks))
        self.counts["model_completed"] += 1
        self.counts["frames_completed"] += len(images)
        return rows


class MockRuntime:
    def predict(self, video, observations, originals):
        pts = video["pts_seconds"]
        if video["clip_id"] == "synthetic_nonempty":
            dense, window, final = [0, 1, 4, 6], [1, 2, 6], [0, 2, 6]
        elif video["clip_id"] == "synthetic_failure":
            dense, window, final = [0], [], [0]
        else:
            dense, window, final = [], [], []
        self.last_result = dict(events=[event(f, pts) for f in final],
            dense_events=[event(f, pts) for f in dense], window_events=[event(f, pts) for f in window],
            candidates=[], windows=[], old_window_candidates=[], old_windows=[],
            build_inputs_calls=1, decision_seconds=0.)
        self.before = deepcopy(self.last_result)
        return self.last_result


def mock_prepare(self, context):
    self.context = context
    self.event_runtime = MockRuntime()
    context.info["dense_context_union"] = dict(head_assets={}, table_model_loaded=False,
        lifting_model_loaded=False, spatial_redecode=False)


def mock_reset(self, meta):
    self.video_meta = meta
    self.video_started = time.perf_counter()
    self.native_pts = {}
    self.observations, self.parent_events, self.qualifying_candidates = [], [], {}
    self.time_source = SimpleNamespace(receipt=lambda: {"synthetic_irregular_native_clock": True})


def mock_process(self, rgb, meta):
    fid, pts = meta["frame_id"], meta["pts"]
    native = fid-1 if fid else None
    self.native_pts[fid] = pts
    detection = None if native is None or native == 3 or self.video_meta.video_id == "synthetic_empty" else ball(native)
    self.observations.append(dict(input_frame=fid, input_pts_seconds=pts,
        native_frame=native, native_pts_seconds=self.native_pts[native] if native is not None else None,
        center_is_padding=native is None, detection=detection))
    return []


def meta(video_id, n_frames):
    return SimpleNamespace(video_id=video_id, width=120, height=90, n_frames=n_frames)


def feed(solution, pts):
    frames = []
    for fid, timestamp in enumerate(pts):
        rgb = np.full((90, 120, 3), 10+fid, dtype=np.uint8)
        frames.append(rgb)
        assert solution.process_frame(rgb, dict(frame_id=fid, pts=timestamp)) == []
    return frames


def execute(output):
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    pts = [0., .033, .071, .115, .166, .2, .248, .289, .337]
    context = SimpleNamespace(output_dir=str(output / "synthetic_outputs"), info={})
    with patch.object(probe.DenseUnionSolution, "prepare", mock_prepare), \
         patch.object(probe.DenseUnionSolution, "reset", mock_reset), \
         patch.object(probe.DenseUnionSolution, "process_frame", mock_process), \
         patch.object(probe.DenseUnionSolution, "finish_capture", lambda self, vm: []), \
         patch.object(probe, "TableModel", MockTable):
        solution = probe.Solution()
        solution.prepare(context)
        first = meta("synthetic_nonempty", len(pts))
        solution.reset(first)
        frames = feed(solution, pts)
        cache_matches = all(np.array_equal(row["rgb"], cv2.resize(frames[f], (40, 30))) and
                            row["pts_seconds"] == pts[f] for f, row in solution.frame_cache.frames.items())
        expected_cache = set(range(8)) - {3}
        only_observed = set(solution.frame_cache.frames) == expected_cache
        out = solution.finish_video(first)
        receipt_path = output / "synthetic_outputs/current_frame_table/synthetic_nonempty.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        batches = deepcopy(solution.table_model.calls)
        original = solution.event_runtime.before
        unchanged = solution.event_runtime.last_result == original and \
            [row.to_dict() for row in out] == [dict(frame_id=e["frame_id"], x=e["x"], y=e["y"]) for e in original["events"]]
        completed_cache = solution.frame_cache
        released_complete = not completed_cache.frames and completed_cache.previous is None and completed_cache.cached_bytes == 0
        empty = meta("synthetic_empty", 3)
        solution.reset(empty)
        feed(solution, pts[:3])
        empty_out = solution.finish_video(empty)
        empty_receipt = json.loads((output / "synthetic_outputs/current_frame_table/synthetic_empty.json").read_text())
        interrupted = meta("synthetic_interrupted", 3)
        solution.reset(interrupted)
        feed(solution, pts[:2])
        abandoned_cache = solution.frame_cache
        assert abandoned_cache.frames
        failure = meta("synthetic_failure", 2)
        solution.reset(failure)
        released_reset = not abandoned_cache.frames and abandoned_cache.previous is None and abandoned_cache.cached_bytes == 0
        feed(solution, pts[:2])
        solution.table_model.fail = True
        propagated = False
        try:
            solution.finish_video(failure)
        except RuntimeError as error:
            propagated = str(error) == "synthetic table execution failure"
        error_receipt = json.loads((output / "synthetic_outputs/current_frame_table/synthetic_failure.json").read_text())
        released_failure = not solution.frame_cache.frames and solution.frame_cache.previous is None and not solution.observations

    rng = np.random.default_rng(20261105)
    rgb = rng.integers(0, 256, size=(91, 137, 3), dtype=np.uint8)
    direct, _ = prepare_table_tensor(rgb, (40, 30))
    cached, _ = prepare_table_tensor(cv2.resize(rgb, (40, 30)), (40, 30))
    decoder = gaussian_decoder()
    yy, xx = np.mgrid[:16, :20]
    heat = np.empty((4, 13, 16, 20), dtype=np.float32)
    for batch in range(4):
        for channel in range(13):
            x, y = 2 + channel % 4 + batch*2, 2 + (channel//4)*3 + batch % 2
            heat[batch, channel] = np.exp(-((xx-x)**2 + (yy-y)**2)/2)
    tensor = torch.from_numpy(heat)
    decoded = decoder(tensor, 137, 91)
    single = np.concatenate([decoder(tensor[i:i+1], 137, 91) for i in range(4)], axis=0)
    tail = decoder(tensor[3:4], 137, 91)
    decoder_diff = float(np.max(np.abs(decoded-single)))
    evidence = {row["frame_id"]: row for row in receipt["table_evidence"]}
    checks = dict(
        official_rgb_native_f_minus_one_exact=cache_matches,
        only_real_center_observations_cached=only_observed,
        no_padding_or_last_native_frame_fabrication=8 not in receipt["capture"]["resized_native_frames"] and
            receipt["capture"]["input_frames_seen"] == len(pts),
        irregular_native_pts_preserved=all(row["pts_seconds"] == pts[row["frame_id"]] for row in receipt["table_evidence"]),
        only_branch_selected_unique_frames=receipt["requested_table_frames"] == [0, 1, 2, 4, 6],
        fixed_four_and_tail_batches=batches == [[0, 1, 2, 4], [6]],
        table_counts_match_requested=receipt["table_model_calls"] == 2 and receipt["table_frames_completed"] == 5,
        original_final_events_unchanged=unchanged and receipt["events_unchanged"],
        geometry_unavailable_keeps_raw_points_and_events=evidence[2]["status"] == "unavailable" and
            evidence[2]["quality"]["reason"] == "four_confident_in_image_corners_unavailable" and
            len(evidence[2]["keypoints_xy"]) == len(evidence[2]["visibility"]) == len(evidence[2]["raw_peak"]) == 13 and
            evidence[2]["ball_relative"] is None and 2 in [e.frame_id for e in out],
        existing_repair_keeps_original_corner_homography=evidence[4]["branch"] == "repair" and
            evidence[4]["quality"]["usable"] and not evidence[4]["strict_geometry"]["usable"] and
            evidence[4]["quality"]["H_plane_to_image"] == evidence[4]["strict_geometry"]["H_plane_to_image"] and
            evidence[4]["repair_diagnostics"]["homography_refit"] is False,
        repair_preserves_raw_extra_point_visibility=evidence[4]["visibility"][8] == 1 and
            evidence[4]["effective_visibility"][8] == 0 and evidence[4]["keypoints_xy"][8] == [65., 40.],
        outside_table_is_evidence_only=evidence[6]["ball_relative"]["table_ray_edge_margin"] < 0 and
            evidence[6]["ball_relative"]["signed_image_boundary_distance_px"] < 0 and 6 in [e.frame_id for e in out],
        original_native_dimensions_preserved=all((row["width"], row["height"]) == (120, 90) for row in evidence.values()),
        empty_video_no_table_calls=empty_out == [] and empty_receipt["table_model_calls"] == 0 and
            empty_receipt["requested_table_frames"] == [] and empty_receipt["table_evidence"] == [],
        completed_video_cache_released=released_complete,
        reset_releases_interrupted_video_cache=released_reset,
        execution_error_propagated_not_missing_geometry=propagated and error_receipt["status"] == "error" and
            error_receipt["error"]["type"] == "RuntimeError",
        failed_video_cache_released=released_failure,
        cached_resize_normalization_exact=bool(torch.equal(direct, cached)),
        actual_gaussian_batch_four_equals_single=decoded.shape == (4, 13, 3) and decoder_diff == 0.,
        actual_gaussian_tail_mapping_exact=bool(np.array_equal(tail[0], decoded[3])),
        actual_gaussian_batch_order_distinct=bool(np.all(np.diff(decoded[:, 0, 0]) > 0)),
    )
    np.savez_compressed(output / "synthetic_gaussian_results.npz", heatmaps=heat, batched=decoded, singles=single, tail=tail)
    sources = [Path(__file__).resolve()] + list((EXP / "versions/v001/participant/pingpang/participant/current_frame_table_v001").glob("*.py"))
    return dict(passed=all(checks.values()), checks=checks, checks_count=len(checks),
                gaussian_batch_single_max_abs_difference=decoder_diff,
                preprocessing_max_abs_difference=float(torch.max(torch.abs(direct-cached))),
                source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
                mock_network=True, actual_public_gaussian_decoder=True, actual_public_preprocessing=True,
                real_model_loads=0, gpu_calls=0, real_videos_read=0, training_runs=0, scoring_runs=0,
                public15_used=False, protected33_used=False, ssh=False,
                scope="One synthetic integration and real CPU Gaussian batch decoding check; not real public-model inference, timing benchmark or accuracy evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/mechanisms_v001")
    parser.add_argument("--summary", type=Path, default=EXP / "analysis/mechanisms_v001.json")
    args = parser.parse_args()
    output, summary = args.output, args.summary
    if output.exists() or summary.exists():
        raise FileExistsError("Preserve existing evidence")
    output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv, completed=False, exit_code=1)
    save(output / "run_status.json", status)
    started = time.perf_counter()
    try:
        report = execute(output)
        save(output / "report.json", report)
        save(summary, report)
        status.update(completed=True, exit_code=0 if report["passed"] else 1)
        message = json.dumps({key: value for key, value in report.items() if key != "source_sha256"}, ensure_ascii=False)
        (output / "console.log").write_text(message+"\n", encoding="utf-8")
        print(message, flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        (output / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(output / "run_status.json", status)
        (output / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
