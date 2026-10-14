"""Frozen y-only decoders of unchanged official ch1; no tracking or labels."""
import cv2
import numpy as np

ARMS = ('official', 'region_y', 'local3_y', 'log3_y')

def decode(heat, width, height):
    if heat.shape != (288, 512) or heat.dtype != np.float32 or not np.isfinite(heat).all():
        raise ValueError('Need finite original float32 ch1')
    mask = heat > .7
    if not mask.any():
        return {a: None for a in ARMS}, dict(status='no_threshold_support')
    ys, xs = np.nonzero(mask)
    weights = heat[ys, xs].astype(np.float64)
    cx = float((xs * weights).sum() / weights.sum())
    cy = float((ys * weights).sum() / weights.sum())
    original = dict(x=cx * width / 512, y=cy * height / 288, conf=float(heat[mask].max()))
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    regions = []
    for label in range(1, count):
        yy, xx = np.nonzero(labels == label)
        ww = heat[yy, xx].astype(np.float64)
        regions.append((float(ww.max()), float(ww.sum()), int(yy[0])*512+int(xx[0]), label, yy, xx, ww))
    peak, total, first, label, yy, xx, ww = min(regions, key=lambda r: (-r[0], -r[1], r[2]))
    region_y = float((yy * ww).sum() / total)
    pk = np.flatnonzero(ww == peak)
    py, px = int(yy[pk[0]]), int(xx[pk[0]])
    local = (np.abs(yy-py) <= 1) & (np.abs(xx-px) <= 1)
    local_y = float((yy[local] * ww[local]).sum() / ww[local].sum())
    log_y, status = region_y, 'fallback_boundary'
    delta = None
    if len(pk) > 1:
        status = 'fallback_tied_peak'
    elif 0 < py < 287:
        values = heat[py-1:py+2, px].astype(np.float64)
        if np.any(values <= 0):
            status = 'fallback_nonpositive_neighbor'
        else:
            log = np.log(values)
            curvature = float(log[0] - 2*log[1] + log[2])
            if curvature >= -1e-12:
                status = 'fallback_flat_or_nonconcave'
            else:
                delta = float(.5*(log[0]-log[2])/curvature)
                if not np.isfinite(delta) or abs(delta) > .5:
                    status = 'fallback_vertex_outside_half_pixel'
                else:
                    log_y, status = py + delta, 'local_log_vertex'
    out = {'official': original}
    for arm, y in [('region_y', region_y), ('local3_y', local_y), ('log3_y', log_y)]:
        out[arm] = dict(x=original['x'], y=y*height/288, conf=original['conf'])
    return out, dict(components=len(regions), selected_label=int(label), selected_area=len(yy),
        peak_heat_x=px, peak_heat_y=py, equal_peak_pixels=len(pk), log_status=status, log_delta=delta,
        region_height=int(yy.max()-yy.min()+1), region_width=int(xx.max()-xx.min()+1),
        original_heat_y=cy, region_heat_y=region_y, local3_heat_y=local_y, log3_heat_y=log_y,
        x_and_confidence_unchanged=True, no_spatial_scale_offset=True)
