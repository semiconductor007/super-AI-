"""Apply the frozen pose rejection after unchanged dense and gap admission."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ..dense_context_v001.runtime import build_inputs
from .visual import candidate_frames


class SharedDenseInputs:
    """Expose already-computed summaries without a second feature construction."""
    def __init__(self, base):
        self.base = base

    def predict(self, video, observations, originals, external_candidates=()):
        tick = time.perf_counter()
        observations = list(observations)
        inputs = build_inputs(video, observations, originals, external_candidates)
        result = self.base.predict_from_inputs(video, observations, *inputs)
        result.update(build_inputs_calls=1, decision_seconds=time.perf_counter()-tick,
                      pose_summary44=inputs[2], pose_original_events=list(result["events"]))
        return result


class Runtime:
    def __init__(self, base, head, visual, owner, receipt_dir, frame_reader=candidate_frames):
        self.base, self.head, self.visual, self.owner = base, head, visual, owner
        self.receipt_dir, self.frame_reader = Path(receipt_dir), frame_reader
        self.base.base = SharedDenseInputs(self.base.base)

    def predict(self, video, observations, originals, external_candidates=()):
        start = time.perf_counter()
        result = self.base.predict(video, observations, originals, external_candidates)
        base_done = time.perf_counter()
        old = result.pop("pose_original_events")
        summaries = result.pop("pose_summary44")
        by_frame = {c["native_frame"]: (i, c) for i, c in enumerate(result["candidates"])}
        old_by_frame = {e["frame_id"]: e for e in old}
        if len(old_by_frame) != len(old):
            raise ValueError("Duplicate original event frames")
        metrics = dict(decoded_frames=0, decode_rgb_seconds=0., pose_calls=0,
                       visual_seconds=0., head_seconds=0.)
        decisions, rejected = [], set()
        path = Path(self.owner.context.input_dir) / self.owner.video_meta.path
        frames = self.frame_reader(path, video, old_by_frame, metrics)
        try:
            for frame_id, rgb in frames:
                row_index, candidate = by_frame[frame_id]
                event = old_by_frame[frame_id]
                ball = candidate["center_observation"]
                if (event["x"], event["y"]) != (ball["x"], ball["y"]):
                    raise ValueError("Pose ball must be the unchanged native observation")
                tick = time.perf_counter()
                persons = self.visual.predict(rgb)
                metrics["visual_seconds"] += time.perf_counter()-tick
                metrics["pose_calls"] += 1
                tick = time.perf_counter()
                row = dict(video_id=video["clip_id"], native_frame_id=frame_id,
                           width=video["width"], height=video["height"], ball=ball)
                decision = self.head.predict(summaries[row_index:row_index+1], [row], [persons])
                metrics["head_seconds"] += time.perf_counter()-tick
                probability = np.asarray(decision["probabilities"])[0].tolist()
                reject = bool(decision["reject"][0])
                if reject:
                    rejected.add(event["candidate_id"])
                decisions.append(dict(candidate_id=event["candidate_id"], frame_id=frame_id,
                    pts_seconds=video["pts_seconds"][frame_id], x=event["x"], y=event["y"],
                    rgb_sha256=hashlib.sha256(rgb.tobytes(order="C")).hexdigest(),
                    persons=persons, probabilities=probability,
                    has_pose=bool(decision["has_pose"][0]), reject=reject))
        finally:
            frames.close()
        current = [e for e in result["events"] if e["candidate_id"] not in rejected]
        gap_ids = {e["candidate_id"] for e in result["events"]} - {e["candidate_id"] for e in old}
        if len(decisions) != len(old) or not gap_ids <= {e["candidate_id"] for e in current}:
            raise ValueError("Pose coverage or unchanged gap preservation differs")
        receipt = dict(schema="pose_gap_runtime.v1", video_id=video["clip_id"],
            decision_mode="dense_gap_then_pose_originals", original_events=len(old),
            parent_events=len(result["events"]), new_gap_events=len(gap_ids),
            selected_events=len(current), rejected_ids=sorted(rejected), gap_ids=sorted(gap_ids),
            gap_records_unchanged=True, existing_records_unchanged=True, readmission=False,
            summary44_reused=True, build_inputs_calls=result["build_inputs_calls"],
            visual_rgb="sequential original-input PyAV RGB24 at exact native frame",
            decisions=decisions, timing_seconds=dict(base=base_done-start,
                pose_stage=time.perf_counter()-base_done, **metrics),
            cost_scope="All decode, visual inference and final decisions included in official finish_video timing")
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        (self.receipt_dir / (video["clip_id"]+".json")).write_text(
            json.dumps(receipt, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        return dict(result, events=current, decision_seconds=time.perf_counter()-start)
