"""Label-free ROI and real-time slots shared by preparation and inference."""
from bisect import bisect_left
from math import floor, isfinite

OFFSETS = tuple(i / 100 for i in range(-28, 29, 4))
MAX_ERROR = 0.06
MAX_GAP = 0.12
EPSILON = 1e-12


def roi_xyxy(width, height, x, y):
    if width <= 0 or height <= 0 or not all(isfinite(v) for v in (x, y)):
        raise ValueError("Invalid image dimensions or observation center")
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Observation lies outside its original image")
    side = min(width, height, max(224, int(round(0.4 * height))))
    left = min(max(int(floor(x - side / 2)), 0), width - side)
    top = min(max(int(floor(y - side / 2)), 0), height - side)
    return [left, top, left + side, top + side]


def nearest_slot(times, target, first_pts, last_pts):
    """Return local feature index, or None; never synthesize a missing image.

    A target strictly inside a >120ms observed-image gap is missing. Actual
    observed endpoints remain usable, including after a gap from the center.
    """
    if target < first_pts - EPSILON or target > last_pts + EPSILON or not times:
        return None
    right = bisect_left(times, target)
    if 0 < right < len(times):
        before, after = times[right - 1], times[right]
        if (target > before + EPSILON and target < after - EPSILON
                and after - before > MAX_GAP + EPSILON):
            return None
    choices = [i for i in (right - 1, right) if 0 <= i < len(times)]
    best = min(choices, key=lambda i: (abs(times[i] - target), times[i]))
    # A numerical tie within the declared clock epsilon chooses the early frame.
    for i in choices:
        if abs(abs(times[i] - target) - abs(times[best] - target)) <= EPSILON and times[i] < times[best]:
            best = i
    return best if abs(times[best] - target) <= MAX_ERROR + EPSILON else None
