"""Run the original Gaussian fits only while the original QC needs them."""
import numpy as np
import torch
from .quality import quality

CORNERS = [0, 1, 4, 5]
REMAINING = [i for i in range(13) if i not in CORNERS]


def decode_reference(heat, decode, width, height):
    assert torch.isfinite(heat).all()
    if heat.ndim != 4 or heat.shape[0] != 1 or heat.shape[1] != 13:
        raise ValueError('Reference heat must have shape (1, 13, H, W)')
    peak = heat.flatten(2).amax(2)[0].numpy()
    visible = peak >= .1
    points = np.full((13, 2), np.nan)
    points[CORNERS] = decode(heat[:, CORNERS], width, height)[0, :, :2]
    # quality exits before reading any extra coordinate for these two reasons.
    # NaNs here only denote points not yet computed; the model heat is finite.
    qc = quality(points, visible, width, height)
    rejected = qc['reason'] in ('four_confident_in_image_corners_unavailable',
                                'degenerate_or_crossed_corners')
    decoded = CORNERS if rejected else list(range(13))
    if not rejected:
        points[REMAINING] = decode(heat[:, REMAINING], width, height)[0, :, :2]
        qc = quality(points, visible, width, height)
    return dict(keypoints_xy=[points[i].tolist() if i in decoded else None for i in range(13)],
                visibility=visible.astype(int).tolist(), raw_peak=peak.tolist(), geometry=qc,
                decode=dict(decoded_point_ids=decoded, skipped_point_ids=[i for i in range(13) if i not in decoded],
                            skipped_coordinates='not_computed', original_gaussian_fit=True))
