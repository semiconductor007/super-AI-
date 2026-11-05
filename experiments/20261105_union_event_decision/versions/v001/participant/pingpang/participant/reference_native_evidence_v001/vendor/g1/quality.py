import numpy as np
import cv2
plane=np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],[1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],[-1,-1],[-1,-1],[-1.37,0],[1.37,0]],float)
def quality(points, visible, w, h):
    corners = [0, 1, 4, 5]
    order = [0, 1, 5, 4]
    if not all((visible[i] and 0 <= points[i, 0] < w and (0 <= points[i, 1] < h) for i in corners)):
        return dict(usable=False, reason='four_confident_in_image_corners_unavailable')
    quad = points[order].astype(np.float32)
    if not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 1:
        return dict(usable=False, reason='degenerate_or_crossed_corners')
    extra = [i for i in [2, 3, 6, 7, 8, 11, 12] if visible[i] and 0 <= points[i, 0] < w and (0 <= points[i, 1] < h)]
    if len(extra) < 3:
        return dict(usable=False, reason='extra_planar_support_unavailable')
    H = cv2.getPerspectiveTransform(plane[corners].astype(np.float32), points[corners].astype(np.float32))
    world = np.c_[plane[extra], np.ones(len(extra))] @ H.T
    if np.any(abs(world[:, 2]) < 1e-08):
        return dict(usable=False, reason='invalid_plane_projection')
    errors = np.linalg.norm(world[:, :2] / world[:, 2:] - points[extra], axis=1)
    limit = 10 * h / 1080
    good = bool(float(errors.max()) <= limit)
    return dict(usable=good, reason='geometry_supported_not_calibrated' if good else 'extra_planar_disagreement', extra_ids=extra, extra_residuals_px=errors.tolist(), limit_px=limit, H_plane_to_image=H.tolist())
