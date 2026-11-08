"""The old E06 spatial calculation, without a whole-video duration argument."""
from math import isfinite
from statistics import median

from ..table_guard_v001.prior import Config, iou, select


def neutral(observations, reason):
    return dict(usable=False, reason=reason, bounds=None, reliability=0., distance_scale=None,
                proves_whole_table=False, observations=observations)


def build_spatial_prior(observations, width, height, config):
    result = neutral(observations, 'disabled')
    if not config.enabled:
        return result
    if min(width, height) <= 0:
        return dict(result, reason='invalid_video_metadata')
    if len(observations) != config.minimum_observations:
        return dict(result, reason='missing_sample_observations')
    boxes = []
    for observation in observations:
        box, score = observation.get('box', []), observation.get('score', 0.)
        if (len(box) != 4 or not all(isfinite(v) for v in box) or not isfinite(score)
                or score < config.confidence_threshold or score > 1
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            return dict(result, reason='invalid_or_weak_table_observation')
        boxes.append(box)
    pairs = [dict(i=i, j=j, iou=iou(a, b)) for i, a in enumerate(boxes)
             for j, b in enumerate(boxes) if j > i]
    reliability = min(p['iou'] for p in pairs)
    if reliability < config.agreement_iou:
        return dict(result, reason='table_observations_disagree', pairs=pairs)
    raw = [median(b[k] for b in boxes) for k in range(4)]
    pad = config.padding_at_1080*height/1080
    bounds = [max(0., raw[0]-pad), max(0., raw[1]-pad),
              min(width, raw[2]+pad), min(height, raw[3]+pad)]
    dispersion = max(max(b[k] for b in boxes)-min(b[k] for b in boxes) for k in range(4))
    scale = max(config.distance_scale_at_1080*height/1080, config.dispersion_multiplier*dispersion)
    return dict(result, usable=True, reason='three_consistent_local_observations',
                raw_box=raw, bounds=bounds, reliability=reliability, distance_scale=scale,
                coordinate_dispersion=dispersion, pairs=pairs,
                reliability_meaning='minimum pairwise box IoU, not a calibrated probability')
