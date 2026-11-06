"""Native 3D nominations inherited from the fixed October z_auto rules.

Source: 20261021_static_revisit/.../z_auto_v001/engine.py.  A registered
native-time +/- 0.16 s window must contain the real center and two observations
on either side.  The old local valley, 0.05 m bottom-height and table XY tests
are retained.  There is deliberately no frame-rate assumption or early cooldown.
Finite lifting output is evidence, not a calibrated probability of a bounce.
"""
from __future__ import annotations

import math
import numbers


WINDOW_SIDE_SECONDS = .16
HEIGHT_LIMIT_METERS = .05
TABLE_WIDTH_METERS = 1.525
TABLE_LENGTH_METERS = 2.74
EPS = 1e-9

SOURCE_RULES = dict(
    source="20261021_static_revisit/versions/v001/participant/pingpang/participant/z_auto_v001/engine.py",
    window_side_seconds=WINDOW_SIDE_SECONDS,
    minimum_observations=5,
    minimum_observations_each_side=2,
    height_limit_meters=HEIGHT_LIMIT_METERS,
    table_xy_bounds_meters=[[0., TABLE_WIDTH_METERS], [0., TABLE_LENGTH_METERS]],
    valley="z[k]<z[k-2], z[k]<z[k+2], z[k]<=z[k-1], z[k]<z[k+1]",
    time_semantics="Actual native PTS; two real observations per side, not a fixed frame offset",
    output_xy="Exact center native observation; never lifted/projected/interpolated coordinates",
    early_cooldown=False,
)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"Expected finite {name}")
    return float(value)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"Invalid {name}")
    return int(value)


def _xy(value, width, height, name):
    if len(value) != 2:
        raise ValueError(f"Invalid {name} shape")
    x, y = [_number(v, name) for v in value]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"{name} outside native image")
    return x, y


def _window(window, width, height, frame_count):
    """Reject malformed inferred evidence; missing evidence is handled outside."""
    frame = _integer(window["center_frame_id"], "3D center frame")
    if frame >= frame_count:
        raise ValueError("3D center frame outside native video")
    center_time = _number(window["center_pts_seconds"], "3D center PTS")
    center_xy = _xy(window["center_xy"], width, height, "3D center XY")
    frames = [_integer(f, "3D observation frame") for f in window["native_frames"]]
    times = [_number(t, "3D observation PTS") for t in window["actual_times_seconds"]]
    xy = [_xy(p, width, height, "3D original XY") for p in window["native_xy"]]
    world = [[_number(v, "3D world position") for v in row]
             for row in window["legacy_world_xyz_m"]]
    bottom = [_number(z, "3D bottom height") for z in window["legacy_z_bottom_m"]]
    size = len(frames)
    if (size < 5 or any(len(values) != size for values in (times, xy, world, bottom)) or
            any(len(row) != 3 for row in world) or frame not in frames or
            any(f >= frame_count for f in frames) or
            any(b <= a for a, b in zip(frames, frames[1:])) or
            any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("Malformed inferred 3D native window")
    index = frames.index(frame)
    if index < 2 or size - index - 1 < 2:
        raise ValueError("Inferred 3D window lacks two actual observations on each side")
    if (abs(times[index] - center_time) > EPS or xy[index] != center_xy or
            any(abs(t - center_time) > WINDOW_SIDE_SECONDS + EPS for t in times)):
        raise ValueError("3D center/window native identity mismatch")
    if "center_token_index" in window and window["center_token_index"] != index:
        raise ValueError("3D center token identity mismatch")
    # Public lifting stores float32 arrays; subtraction before JSON conversion
    # can differ from Python float subtraction by a few last-place bits.
    if any(abs(z - (point[2] - .02)) > 1e-6 for z, point in zip(bottom, world)):
        raise ValueError("3D bottom-height transform mismatch")
    # Slopes use actual PTS.  Their signs reproduce the old two-observation
    # valley checks without converting native frame IDs through an FPS value.
    left_slope = (bottom[index] - bottom[index-2]) / (center_time - times[index-2])
    right_slope = (bottom[index+2] - bottom[index]) / (times[index+2] - center_time)
    valley = (left_slope < 0 < right_slope and bottom[index] <= bottom[index-1]
              and bottom[index] < bottom[index+1])
    height_pass = abs(bottom[index]) <= HEIGHT_LIMIT_METERS
    xy_pass = (0 <= world[index][0] <= TABLE_WIDTH_METERS and
               0 <= world[index][1] <= TABLE_LENGTH_METERS)
    return dict(frame_id=frame, pts_seconds=center_time, x=center_xy[0], y=center_xy[1],
                candidate_id=window["candidate_id"], z_bottom_m=bottom[index],
                legacy_world_xyz_m=world[index], center_is_valley=bool(valley),
                height_pass=bool(height_pass), xy_pass=bool(xy_pass),
                support_frame_ids=[frames[index-2], frames[index-1], frame,
                                   frames[index+1], frames[index+2]],
                support_pts_seconds=[times[index-2], times[index-1], center_time,
                                     times[index+1], times[index+2]],
                left_slope_m_per_second=left_slope,
                right_slope_m_per_second=right_slope)


def nominate_events(evidence):
    """Return all reliable 3D centers before conflict handling, including misses.

Ordinary reference/window unavailability produces no nomination.  Corrupt,
nonfinite or identity-inconsistent inferred model output is an execution error
and must not be hidden by the caller as an ordinary 2D fallback.
"""
    reference = evidence["reference"]
    result = dict(events=[], diagnostics=[], status="unavailable", reason=None,
                  source_rules=dict(SOURCE_RULES))
    if reference["status"] != "available":
        result.update(reason=reference.get("reason", "reference_unavailable"),
                      counts=dict(inferred_windows=0, nominations=0))
        return result
    selected = reference["selected_frame_id"]
    attempt = next((row for row in reference["attempts"] if row["frame_id"] == selected), None)
    if attempt is None or attempt["geometry"]["usable"] is not True:
        raise ValueError("Available 3D reference lacks the selected usable geometry")
    meta = evidence["meta"]
    width = _integer(meta["width"], "native width", 1)
    height = _integer(meta["height"], "native height", 1)
    frame_count = _integer(meta["frame_count"], "native frame count", 1)
    seen, inferred = set(), 0
    for window in evidence["windows"]:
        frame = _integer(window["center_frame_id"], "window center frame")
        if frame in seen:
            raise ValueError("Duplicate 3D center frame")
        seen.add(frame)
        if window["status"] != "inferred":
            result["diagnostics"].append(dict(frame_id=frame, nominated=False,
                reason=window.get("reason", "window_unavailable")))
            continue
        if window.get("model_available") is not True:
            raise ValueError("Inferred 3D window does not identify available model output")
        inferred += 1
        row = _window(window, width, height, frame_count)
        accepted = row["center_is_valley"] and row["height_pass"] and row["xy_pass"]
        reason = ("reliable_legacy_z_valley" if accepted else
                  "not_local_z_valley" if not row["center_is_valley"] else
                  "bottom_height_outside_table_contact_band" if not row["height_pass"] else
                  "world_xy_outside_table")
        result["diagnostics"].append(dict(**row, nominated=accepted, reason=reason))
        if accepted:
            result["events"].append(dict(**row, sources=["native_3d_valley"]))
    result["events"].sort(key=lambda row: (row["pts_seconds"], row["frame_id"]))
    if any(b["pts_seconds"] <= a["pts_seconds"]
           for a, b in zip(result["events"], result["events"][1:])):
        raise ValueError("3D nominations must identify unique increasing native times")
    result.update(status="evaluated" if inferred else "unavailable",
                  reason="native_3d_windows_evaluated" if inferred else "no_inferred_windows",
                  counts=dict(inferred_windows=inferred, nominations=len(result["events"])))
    return result
