"""Reference-to-current LK correspondences, unchanged similarity QC, SIFT fallback.

This changes registration inputs and can change events. It is not a fidelity-only
optimization. The injected original kernel owns the same reference SIFT points,
mask, original descriptors, seed, and per-frame fallback implementation.
"""
import cv2
import numpy as np


def apply(p, H):
    p = np.asarray(p, float)
    return p @ np.asarray(H)[:2, :2].T + np.asarray(H)[:2, 2]


def fit_correspondences(src, dst, centroid, cfg):
    """Same original fit_frame RANSAC, heldout split, stats and every QC gate."""
    q = cfg['quality']
    d = {'status': 'unknown', 'matches': len(src)}
    if len(src) < q['min_matches']:
        return {**d, 'reason': 'insufficient_matches'}
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    test = np.arange(len(src)) % 4 == 0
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
    return {**d, 'status': 'accepted' if all(gates.values()) else 'unknown', 'reason': 'registration_pass' if all(gates.values()) else 'registration_qc_failed', 'H_source_to_reference': H.tolist(), 'stats': stats, 'gates': gates}


def scalar(x):
    if isinstance(x, dict): return {k: scalar(v) for k, v in x.items()}
    if isinstance(x, list): return [scalar(v) for v in x]
    return x.item() if hasattr(x, 'item') else x


def inside(points, shape):
    h, w = shape[:2]
    return np.isfinite(points).all(axis=1) & (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)


class LKRegistrationKernel:
    def __init__(self, original, reference_image):
        self.original = original
        self.reference_image = reference_image
        seen, keep = set(), []
        for i, kp in enumerate(original.kp):
            key = tuple(round(float(v), 3) for v in kp.pt)
            if key not in seen:
                seen.add(key)
                keep.append(i)
        self.reference_indices = np.asarray(keep, int)
        self.reference_points = np.asarray([original.kp[i].pt for i in keep], np.float32).reshape(-1, 2)

    @staticmethod
    def track(before, after, points):
        return cv2.calcOpticalFlowPyrLK(before, after, points.reshape(-1, 1, 2), None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01),
            minEigThreshold=1e-4)

    def _attempt(self, f, image):
        n = len(self.reference_points)
        info = dict(reference_sift_points=len(self.original.kp), unique_reference_points=n,
                    forward_valid=0, backward_valid=0, bidirectional_pass=0,
                    fb_threshold_halfres_px=1.0)
        if not n:
            return dict(status='unknown', reason='no_reference_points'), info
        current, forward_status, _ = self.track(self.reference_image, image, self.reference_points)
        if current is None or forward_status is None:
            return dict(status='unknown', reason='no_forward_output'), info
        current = current.reshape(-1, 2)
        valid = forward_status.ravel().astype(bool) & inside(current, image.shape) & inside(self.reference_points, self.reference_image.shape)
        selected = np.flatnonzero(valid)
        info['forward_valid'] = len(selected)
        if not len(selected):
            return dict(status='unknown', reason='no_valid_forward_points'), info
        backward, backward_status, _ = self.track(image, self.reference_image, current[selected])
        if backward is None or backward_status is None:
            return dict(status='unknown', reason='no_backward_output'), info
        backward = backward.reshape(-1, 2)
        backward_valid = backward_status.ravel().astype(bool) & inside(backward, self.reference_image.shape)
        info['backward_valid'] = int(backward_valid.sum())
        fb = np.linalg.norm(backward - self.reference_points[selected], axis=1)
        keep = selected[backward_valid & np.isfinite(fb) & (fb <= 1.0)]
        # selected/keep preserve original reference index order, never quality-sort.
        info['bidirectional_pass'] = len(keep)
        cv2.setRNGSeed(self.original.config['seed'] + f)
        result = fit_correspondences(np.asarray(current[keep], float)*2,
            np.asarray(self.reference_points[keep], float)*2, self.original.centroid, self.original.config)
        return result, info

    def one(self, f, image):
        if f == self.original.reference:
            return dict(self.original.one(f, image), registration_method='reference_identity')
        try:
            result, info = self._attempt(f, image)
        except cv2.error as ex:
            result = dict(status='unknown', reason='lk_opencv_error')
            info = dict(error_type=type(ex).__name__)
        info['lk_status'] = result['status']
        info['lk_reason'] = result['reason']
        if result['status'] == 'accepted':
            return dict(frame_id=f, **scalar(self.original.coordinates.native_record(result)),
                        registration_method='lk', lk_diagnostics=scalar(info))
        # The original one() resets seed+frame and uses original SIFT/BF/QC.
        info['lk_qc'] = scalar(result)
        return dict(self.original.one(f, image), registration_method='sift_fallback', lk_diagnostics=scalar(info))
