"""Native observation identity and complete future-context buffering; no models."""
from __future__ import annotations

import hashlib
import json
import math
import time

from ..candidate_heads_2d_v001.features import extract_candidate

FUTURE_SECONDS = .30
TIME_EPSILON = 1e-12


def feature_sha(value):
    payload = {key: value[key] for key in ("sequence_2d", "summary_2d")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


class StreamFilter:
    def __init__(self, width, height, frame_count, mode, predictor):
        if (mode not in ("joint", "tcn") or any(type(v) is not int or v <= 0
                for v in (width, height, frame_count))):
            raise ValueError("Invalid dimensions/count/deletion mode")
        self.width, self.height, self.frame_count = width, height, frame_count
        self.mode, self.predictor = mode, predictor
        self.pts, self.observations, self.pending, self.decisions = [], {}, [], []
        self.seen_centers = set()
        self.closed = False
        self.feature_seconds = self.head_seconds = 0.
        self.padding_calls = self.detect_calls = 0

    def observe(self, input_frame, pts, detection):
        """One existing detector call at input f observes native f-1, not f."""
        if self.closed or type(input_frame) is not int or input_frame != len(self.pts):
            raise ValueError("Non-contiguous or closed input lifecycle")
        if input_frame >= self.frame_count or not math.isfinite(pts) or (self.pts and pts <= self.pts[-1]):
            raise ValueError("Invalid native input clock")
        self.pts.append(float(pts))
        self.detect_calls += 1
        if input_frame == 0:
            self.padding_calls += 1
            return
        if detection is None:
            return
        if (not isinstance(detection, dict) or
                any(type(detection.get(k)) not in (int, float) or not math.isfinite(detection[k]) for k in ("x", "y", "conf")) or
                not 0 <= detection["x"] < self.width or not 0 <= detection["y"] < self.height or
                not 0 <= detection["conf"] <= 1):
            raise ValueError("Invalid real detector observation")
        native = input_frame - 1
        self.observations[native] = dict(frame_id=native, pts=self.pts[native],
            **{key: detection[key] for key in ("x", "y", "conf")})

    def enqueue(self, events):
        for event in events:
            fid = event.frame_id
            if type(fid) is not int or fid in self.seen_centers or fid not in self.observations:
                raise ValueError("Parent center is absent or repeated")
            center = self.observations[fid]
            if event.x != center["x"] or event.y != center["y"]:
                raise ValueError("Parent center XY differs from the original raw observation")
            if self.seen_centers and fid <= max(self.seen_centers):
                raise ValueError("Parent output order changed")
            self.seen_centers.add(fid)
            self.pending.append((event, len(self.pts) - 1))

    def release(self, *, eof=False):
        if self.closed:
            raise ValueError("Repeated finish/release")
        if eof and len(self.pts) != self.frame_count:
            raise ValueError("Video ended before declared native frame count")
        # No detection at input n-1 observes native n-1; last observed frame is n-2.
        latest_observed_time = self.pts[-2] if len(self.pts) >= 2 else -math.inf
        count = 0
        for event, _ in self.pending:
            if not eof and latest_observed_time <= self.pts[event.frame_id] + FUTURE_SECONDS + TIME_EPSILON:
                break
            count += 1
        ready, self.pending = self.pending[:count], self.pending[count:]
        outputs = []
        for event, queued_input in ready:
            started = time.perf_counter()
            feature = extract_candidate(list(self.observations.values()), event.frame_id,
                                        self.pts, self.width, self.height)
            self.feature_seconds += time.perf_counter() - started
            if feature["status_2d"] != "available":
                raise ValueError("Exact parent center feature unavailable: " + feature["reason"])
            started = time.perf_counter()
            result = self.predictor(feature)
            self.head_seconds += time.perf_counter() - started
            flag = result[self.mode + "_delete"]
            if type(flag) is not bool:
                raise ValueError("Predictor delete flag must be boolean")
            self.decisions.append(dict(native_frame=event.frame_id, x=event.x, y=event.y,
                center_pts=self.pts[event.frame_id], parent_emitted_at_input_frame=queued_input,
                released_at_input_frame=len(self.pts) - 1, released_at_eof=eof,
                added_wait_seconds=self.pts[-1] - self.pts[queued_input],
                center_to_release_seconds=self.pts[-1] - self.pts[event.frame_id],
                deleted=flag, feature_sha256=feature_sha(feature),
                slot_native_frames=[s["native_frame"] for s in feature["slots"]],
                scores=result))
            if not flag:
                outputs.append(event)  # Original Landing instance; no reconstruction/rounding.
        if eof:
            if self.pending:
                raise AssertionError("EOF left pending parent events")
            self.closed = True
        return outputs

    def receipt(self):
        return dict(mode=self.mode, frames=len(self.pts), detector_calls=self.detect_calls,
            padding_calls=self.padding_calls, raw_observations=len(self.observations),
            parent_events=len(self.seen_centers), kept=sum(not x["deleted"] for x in self.decisions),
            deleted=sum(x["deleted"] for x in self.decisions), pending=len(self.pending),
            feature_seconds=self.feature_seconds, head_seconds_including_thread_context=self.head_seconds,
            closed=self.closed, decisions=self.decisions, native_pts=self.pts,
            observations=list(self.observations.values()))
