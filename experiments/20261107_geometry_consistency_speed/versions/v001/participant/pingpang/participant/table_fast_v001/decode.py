"""Original Gaussian solver with CPU peak/window extraction only.

No change to the objective, initial point, bounds, numerical gradient, optimizer
defaults, fallback, or pixel-center scaling. All 13 points are still fitted.
"""
import numpy as np
from scipy.optimize import minimize


_Y, _X = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
_XY = np.stack((_X.flatten(), _Y.flatten()))
_INIT = np.array([1, 1, 1., 1.], dtype=np.float32)
_BOUNDS = [(0, 3), (0, 3), (.5, 3), (.5, 3)]


def gaussian_2d_loss(params, xy, window_flat):
    # Deliberately retain the author's operation order for the solver objective.
    x0, y0, sigma_x, sigma_y = params
    x, y = xy
    sigma_x = max(.5, sigma_x)
    sigma_y = max(.5, sigma_y)
    gaussian = np.exp(-((x - x0) ** 2 / (2 * sigma_x ** 2) +
                        (y - y0) ** 2 / (2 * sigma_y ** 2)))
    return np.mean((gaussian - window_flat) ** 2)


def extract_position_gaussian(heatmaps, image_width, image_height, threshold=.1):
    if heatmaps.ndim != 4:
        raise ValueError("Heatmaps must have shape (B, C, H, W)")
    # The public wrapper passes a finite, CPU tensor after the unchanged D2H.
    if heatmaps.device.type != "cpu":
        raise ValueError("Optimized Gaussian decoder requires a CPU heatmap")
    array = heatmaps.detach().numpy()
    batch_size, channels, height, width = array.shape
    positions = np.zeros((batch_size, channels, 3))
    for b in range(batch_size):
        flat = array[b].reshape(channels, -1)
        maxima = np.argmax(flat, axis=1)
        yy, xx = maxima // width, maxima % width
        for c in range(channels):
            y, x = int(yy[c]), int(xx[c])
            # Only nine values need padding, not all C*H*W heatmap values.
            window = np.zeros((3, 3), dtype=array.dtype)
            y0, y1 = max(0, y - 1), min(height, y + 2)
            x0, x1 = max(0, x - 1), min(width, x + 2)
            window[y0-y+1:y1-y+1, x0-x+1:x1-x+1] = array[b, c, y0:y1, x0:x1]
            values = window.flatten()
            result = minimize(lambda params: gaussian_2d_loss(params, _XY, values),
                              _INIT, method="L-BFGS-B", bounds=_BOUNDS)
            if result.success:
                x_offset, y_offset = result.x[0], result.x[1]
            else:
                y_peak, x_peak = np.where(window == window.max())
                x_offset, y_offset = float(np.mean(x_peak)), float(np.mean(y_peak))
            # Parent explicitly converts integer peak coordinates to float32.
            positions[b, c, 0] = np.float32(x) - 1 + x_offset
            positions[b, c, 1] = np.float32(y) - 1 + y_offset
            # Preserve the author's overwritten visibility column. The wrapper
            # independently derives real visibility from original heat peaks.
            positions[b, c, 2] = 1
    positions[:, :, 0] = (positions[:, :, 0] + .5) * (image_width / width) - .5
    positions[:, :, 1] = (positions[:, :, 1] + .5) * (image_height / height) - .5
    return positions
