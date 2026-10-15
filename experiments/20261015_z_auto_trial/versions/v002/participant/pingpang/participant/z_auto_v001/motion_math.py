"""Unchanged functions from teammate motion_compensation_v2.py; source hash in provenance."""
import numpy as np
import cv2
def apply(p, H):
    p = np.asarray(p, float)
    return p @ np.asarray(H)[:2, :2].T + np.asarray(H)[:2, 2]

def fit_frame(kp, des, refkp, refdes, centroid, cfg, matcher):
    q = cfg['quality']
    d = {'status': 'unknown'}
    if des is None or refdes is None or len(des) < 2 or (len(refdes) < 2):
        return {**d, 'reason': 'insufficient_features'}
    pairs = matcher.knnMatch(des, refdes, k=2)
    back = matcher.match(refdes, des)
    reverse = {m.queryIdx: m.trainIdx for m in back}
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    good.sort(key=lambda m: (m.queryIdx, m.trainIdx))
    d['matches'] = len(good)
    if len(good) < q['min_matches']:
        return {**d, 'reason': 'insufficient_matches'}
    src = np.array([kp[m.queryIdx].pt for m in good]) * 2
    dst = np.array([refkp[m.trainIdx].pt for m in good]) * 2
    test = np.arange(len(good)) % 4 == 0
    train = ~test
    M, mask = cv2.estimateAffinePartial2D(src[train], dst[train], method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.995, refineIters=10)
    if M is None:
        return {**d, 'reason': 'fit_failed'}
    H = np.vstack([M, [0, 0, 1]])
    inliers = mask.ravel().astype(bool)
    res = np.linalg.norm(apply(src[test], H) - dst[test], axis=1)
    span = np.ptp(src[train][inliers], axis=0) if inliers.any() else np.zeros(2)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    disp = float(np.linalg.norm(apply(np.array([centroid]), H)[0] - centroid))
    stats = {'train_count': int(train.sum()), 'train_inliers': int(inliers.sum()), 'train_inlier_ratio': float(inliers.mean()), 'holdout_count': int(test.sum()), 'holdout_median_px': float(np.median(res)), 'holdout_p75_px': float(np.percentile(res, 75)), 'inlier_span_px': span.tolist(), 'scale': scale, 'rotation_degrees': angle, 'table_centroid_displacement_px': disp}
    gates = {'train_inliers': stats['train_inliers'] >= q['min_train_inliers'], 'inlier_ratio': stats['train_inlier_ratio'] >= q['min_inlier_ratio'], 'holdout_count': stats['holdout_count'] >= q['min_holdout'], 'median': stats['holdout_median_px'] <= q['holdout_median_max_px'], 'p75': stats['holdout_p75_px'] <= q['holdout_p75_max_px'], 'span_x': span[0] >= q['inlier_span_min_x_px'], 'span_y': span[1] >= q['inlier_span_min_y_px'], 'scale': q['scale_range'][0] <= scale <= q['scale_range'][1], 'rotation': abs(angle) <= q['rotation_abs_max_degrees'], 'displacement': disp <= q['table_centroid_displacement_max_px']}
    return {**d, 'status': 'accepted' if all(gates.values()) else 'unknown', 'reason': 'registration_pass' if all(gates.values()) else 'registration_qc_failed', 'H_source_to_reference': H.tolist(), 'stats': stats, 'gates': gates, 'validation_matches': {'source_xy': src[test].tolist(), 'reference_xy': dst[test].tolist(), 'residual_px': res.tolist()}}
