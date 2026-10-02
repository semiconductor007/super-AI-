"""Frozen, label-free heuristics for correctly aligned ball trajectories.

Input: rows of [frame_id, x, y, confidence, optional_visibility], in original
image coordinates (y down). Missing detections may be omitted or non-finite.
Output: (event dictionaries, diagnostics). Event ``score`` is a heuristic
ranking score, NOT a calibrated probability. No event-training labels are used.

This module cannot reliably distinguish racket contact from table contact using
2D ball coordinates alone. An optional image-space table polygon rejects events
outside the table; general 2D-turn candidates require that polygon. Perspective
can hide a bounce's y reversal, so the default intentionally misses such cases.
No smoothing is performed across a candidate. Coordinates and frame IDs are
returned from its ORIGINAL observation, never from a shifted frame or a fit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BounceConfig:
    mode: str = "robust"  # robust | official
    min_confidence: float = 0.25
    max_gap: int = 1  # interpolate at most this many missing frames
    window: int = 2  # frames on EACH side; never smooth across the turn
    min_gap: int = 6  # temporal nonmaximum suppression, in frames
    min_fall: float = 2.0  # original-image px, multiplied by pixel_scale
    min_rise: float = 1.0
    min_down_speed: float = 0.75  # px/frame
    min_up_speed: float = 0.5
    min_y_velocity_change: float = 2.5
    min_turn_degrees: float = 8.0
    min_2d_turn_degrees: float = 35.0
    min_2d_velocity_change: float = 5.0
    enable_2d_turns: bool = False  # additionally requires table_polygon
    outlier_floor: float = 40.0
    outlier_speed_factor: float = 4.0
    pixel_scale: float = 1.0  # e.g. frame height / 1080; FPS assumed 25
    official_frame_offset: int = 0  # set -1 ONLY for the original lagged detector


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray casting with boundary accepted; avoids another dependency."""
    x, y = point
    inside = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        ab = b - a
        ap = point - a
        cross = ab[0] * ap[1] - ab[1] * ap[0]
        if abs(cross) <= 1e-7 and np.dot(ap, point - b) <= 1e-7:
            return True
        if (a[1] > y) != (b[1] > y):
            edge_x = a[0] + (y - a[1]) * ab[0] / ab[1]
            if x < edge_x:
                inside = not inside
    return inside


def _slope(points: np.ndarray) -> np.ndarray:
    times = points[:, 0] - points[:, 0].mean()
    return (times[:, None] * points[:, 1:3]).sum(0) / np.dot(times, times)


def _remove_isolated(track: np.ndarray, cfg: BounceConfig) -> tuple[np.ndarray, list[int]]:
    """Reject ONLY isolated, exceptionally fast out-and-back detections.

    Neighboring speeds exclude the two edges touching the suspect point. This
    protects an ordinary sharp bounce from a generic median-filter operation.
    """
    rejected = []
    for i in range(2, len(track) - 2):
        dt = np.diff(track[i - 1:i + 2, 0])
        if np.any(dt > cfg.max_gap + 1):
            continue
        lo, hi = max(0, i - 3), min(len(track) - 1, i + 3)
        context = [np.linalg.norm(track[k + 1, 1:3] - track[k, 1:3]) /
                   (track[k + 1, 0] - track[k, 0])
                   for k in range(lo, hi) if k not in (i - 1, i)
                   and track[k + 1, 0] - track[k, 0] <= cfg.max_gap + 1]
        if len(context) < 2:
            continue
        limit = max(cfg.outlier_floor * cfg.pixel_scale,
                    cfg.outlier_speed_factor * float(np.median(context)))
        left, point, right = track[i - 1:i + 2, 1:3]
        incoming = np.linalg.norm(point - left) / dt[0]
        outgoing = np.linalg.norm(right - point) / dt[1]
        bridge = np.linalg.norm(right - left) / dt.sum()
        if min(incoming, outgoing) > limit and bridge < limit / 2:
            rejected.append(i)
    keep = np.ones(len(track), dtype=bool)
    keep[rejected] = False
    return track[keep], track[rejected, 0].astype(int).tolist()


def _segments(track: np.ndarray, cfg: BounceConfig) -> tuple[list[np.ndarray], int]:
    # Sixth column marks original observations; interpolation can support a
    # candidate but can never itself become an event coordinate/frame.
    segments, points, filled = [], [], 0
    for row in track:
        if points:
            previous = points[-1]
            gap = int(row[0] - previous[0] - 1)
            if gap > cfg.max_gap:
                segments.append(np.asarray(points))
                points = []
            elif gap:
                for step in range(1, gap + 1):
                    alpha = step / (gap + 1)
                    interp = (1 - alpha) * previous[:5] + alpha * row
                    interp[3] = min(previous[3], row[3]) * 0.75
                    points.append(np.r_[interp, 0.0])
                    filled += 1
        points.append(np.r_[row, 1.0])
    if points:
        segments.append(np.asarray(points))
    return segments, filled


def detect_bounces(
    trajectory: np.ndarray,
    config: Optional[BounceConfig] = None,
    visibility: Optional[np.ndarray] = None,
    table_polygon: Optional[np.ndarray] = None,
) -> tuple[list[dict], dict]:
    """Detect events without changing the supplied observation frame alignment.

    ``official`` reproduces the reference's chronological local-y-maximum rule:
    confidence >= .75, fall >= 2 px, rise >= 1 px, minimum gap 10 frames. Its
    original detector's -1 frame compensation is deliberately disabled unless
    explicitly configured; BlurBall trajectories should already be aligned.
    The official mode skips robust filtering, ROI gating and interpolation.
    """
    cfg = config or BounceConfig()
    if cfg.mode not in ("robust", "official"):
        raise ValueError("mode must be robust or official")
    if cfg.window < 1 or cfg.max_gap < 0 or cfg.min_gap < 1 or cfg.pixel_scale <= 0:
        raise ValueError("invalid temporal window, gap or pixel scale")
    track = np.array(trajectory, dtype=float, copy=True)
    if track.size == 0:
        track = np.empty((0, 4))
    if track.ndim != 2 or track.shape[1] not in (4, 5):
        raise ValueError("trajectory must have columns frame_id,x,y,confidence[,visibility]")
    if not np.all(np.isfinite(track[:, 0])) or np.any(track[:, 0] != np.floor(track[:, 0])):
        raise ValueError("frame IDs must be finite integers")
    if np.any(track[:, 0] < 0):
        raise ValueError("frame IDs must be nonnegative")
    if track.shape[1] == 4:
        track = np.column_stack((track, np.ones(len(track))))
    if visibility is not None:
        supplied_visibility = np.asarray(visibility)
        if supplied_visibility.shape != (len(track),):
            raise ValueError("visibility must have one entry per trajectory row")
        track[:, 4] = supplied_visibility
    track = track[np.argsort(track[:, 0], kind="stable")]
    if np.any(np.diff(track[:, 0]) == 0):
        raise ValueError("duplicate frame IDs are ambiguous")
    threshold = 0.75 if cfg.mode == "official" else cfg.min_confidence
    valid = np.isfinite(track).all(1) & (track[:, 3] >= threshold) & (track[:, 4] > 0)
    diag = {"config": asdict(cfg), "input_rows": len(track),
            "accepted_observations": int(valid.sum()), "removed_outlier_frames": [],
            "interpolated_frames": 0, "segments": 0, "candidates": 0,
            "outside_table": 0, "suppressed_candidates": 0,
            "limitation": "Untrained 2D heuristic; racket contact may remain and perspective may hide bounces."}
    track = track[valid]
    if cfg.mode == "official":
        events, last = [], -10000
        for i in range(1, len(track) - 1):
            fid, x, y, confidence, _ = track[i]
            if fid - last >= 10 and y > track[i - 1, 2] and y >= track[i + 1, 2] \
                    and y - track[i - 1, 2] >= 2 and y - track[i + 1, 2] >= 1:
                events.append({"frame_id": max(0, int(fid) + cfg.official_frame_offset),
                               "x": float(x), "y": float(y), "score": float(confidence)})
                last = fid
        diag.update(candidates=len(events), events=len(events))
        return events, diag
    polygon = None if table_polygon is None else np.asarray(table_polygon, dtype=float)
    if polygon is not None and (polygon.ndim != 2 or polygon.shape[1] != 2
                                or len(polygon) < 3 or not np.isfinite(polygon).all()):
        raise ValueError("table_polygon must be at least three finite image-space xy points")
    track, diag["removed_outlier_frames"] = _remove_isolated(track, cfg)
    segments, diag["interpolated_frames"] = _segments(track, cfg)
    diag["segments"] = len(segments)
    candidates = []
    w, scale = cfg.window, cfg.pixel_scale
    for segment in segments:
        for i in range(w, len(segment) - w):
            point = segment[i]
            if not point[5]:
                continue
            before, after = segment[i - w:i + 1], segment[i:i + w + 1]
            if before[:-1, 5].sum() == 0 or after[1:, 5].sum() == 0:
                continue
            incoming, outgoing = _slope(before), _slope(after)
            speed_product = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
            if speed_product <= 1e-8:
                continue
            cosine = np.clip(np.dot(incoming, outgoing) / speed_product, -1.0, 1.0)
            turn = float(np.degrees(np.arccos(cosine)))
            delta = outgoing - incoming
            y = point[2]
            reversal = (y >= segment[i - 1, 2] and y >= segment[i + 1, 2]
                        and y - before[0, 2] >= cfg.min_fall * scale
                        and y - after[-1, 2] >= cfg.min_rise * scale
                        and incoming[1] >= cfg.min_down_speed * scale
                        and outgoing[1] <= -cfg.min_up_speed * scale
                        and -delta[1] >= cfg.min_y_velocity_change * scale
                        and turn >= cfg.min_turn_degrees)
            # A flight apex has incoming y<0, outgoing y>0. Require an upward
            # impulse even for 2D turns, and table support, to exclude that case.
            two_d = (cfg.enable_2d_turns and polygon is not None
                     and turn >= cfg.min_2d_turn_degrees
                     and np.linalg.norm(delta) >= cfg.min_2d_velocity_change * scale
                     and delta[1] <= -cfg.min_y_velocity_change * scale)
            if not (reversal or two_d):
                continue
            if polygon is not None and not _inside(point[1:3], polygon):
                diag["outside_table"] += 1
                continue
            confidence = float(np.clip(np.mean(np.r_[before[:, 3], after[1:, 3]]), 0, 1))
            turn_strength = min(turn / 60.0, 1.0)
            impulse_strength = min(-delta[1] / (4 * cfg.min_y_velocity_change * scale), 1.0)
            score = float(0.45 * confidence + 0.25 * turn_strength + 0.30 * impulse_strength)
            candidates.append({"frame_id": int(point[0]), "x": float(point[1]),
                               "y": float(y), "score": score})
    diag["candidates"] = len(candidates)
    events = []
    for candidate in sorted(candidates, key=lambda p: (-p["score"], p["frame_id"])):
        if all(abs(candidate["frame_id"] - event["frame_id"]) >= cfg.min_gap for event in events):
            events.append(candidate)
    events.sort(key=lambda event: event["frame_id"])
    diag.update(events=len(events), suppressed_candidates=len(candidates) - len(events))
    return events, diag
