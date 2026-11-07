"""Continuous ball-relative person geometry; no nearest-person assignment."""
import numpy as np

PERSON_FEATURE_NAMES = ('box_center_dx_over_h', 'box_center_dy_over_h',
                        'log_box_aspect', 'log_height_fraction', 'log_width_fraction', 'person_score') + tuple(
    f'keypoint_{j}_{kind}' for j in range(17) for kind in ('ball_dx_over_h', 'ball_dy_over_h', 'raw_score'))


def person_features(row, persons):
    """Return valid person rows and raw detection scores, without a score cutoff.

    Keypoint third coordinates are not treated as visibility/confidence. Raw
    keypoint scores are signed-log transformed, not turned into probabilities.
    """
    ball = row['ball']
    output, weights = [], []
    for p in persons:
        box = np.asarray(p['box_xyxy'], dtype=np.float64)
        keypoints = np.asarray(p['keypoints'], dtype=np.float64)
        scores = np.asarray(p['keypoint_scores'], dtype=np.float64)
        confidence = float(p['score'])
        if box.shape != (4,) or keypoints.shape != (17, 3) or scores.shape != (17,):
            continue
        if not (np.isfinite(box).all() and np.isfinite(keypoints[:, :2]).all() and np.isfinite(scores).all()
                and np.isfinite(confidence) and 0 < confidence <= 1):
            continue
        width, height = box[2]-box[0], box[3]-box[1]
        if width <= 0 or height <= 0:
            continue
        center = (box[:2]+box[2:])/2
        values = [np.arcsinh((ball['x']-center[0])/height),
                  np.arcsinh((ball['y']-center[1])/height),
                  np.log(width/height), np.log(height/row['height']),
                  np.log(width/row['width']), confidence]
        for j in range(17):
            values.extend((np.arcsinh((ball['x']-keypoints[j, 0])/height),
                           np.arcsinh((ball['y']-keypoints[j, 1])/height),
                           np.sign(scores[j])*np.log1p(abs(scores[j]))))
        output.append(values)
        weights.append(confidence)
    features = np.asarray(output, dtype=np.float32).reshape(-1, len(PERSON_FEATURE_NAMES))
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite person geometry')
    return features, np.asarray(weights, dtype=np.float32)


def pad_persons(feature_rows, weight_rows):
    width = max(1, max((len(x) for x in feature_rows), default=0))
    features = np.zeros((len(feature_rows), width, len(PERSON_FEATURE_NAMES)), dtype=np.float32)
    weights = np.zeros((len(feature_rows), width), dtype=np.float32)
    for i, (x, w) in enumerate(zip(feature_rows, weight_rows)):
        assert len(x) == len(w)
        features[i, :len(x)] = x
        weights[i, :len(w)] = w
    return features, weights
