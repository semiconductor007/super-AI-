"""G1: explicit native <-> 1920x1080 registration coordinates.

Similarity fitting/QC remains in the historical reference-pixel space. Consumers
receive a native-pixel affine matrix and conservative native residual bounds.
"""
import copy
import numpy as np


class RegistrationCoordinates:
    def __init__(self, width=1920, height=1080):
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError('Positive finite image dimensions required')
        self.width, self.height = int(width), int(height)
        self.identity = self.width == 1920 and self.height == 1080
        self.forward = np.diag([1920. / width, 1080. / height, 1.])
        self.inverse = np.diag([width / 1920., height / 1080., 1.])
        self.residual_bound_scale = max(width / 1920., height / 1080.)

    def canonical_points(self, points):
        points = np.asarray(points)
        # Preserve the exact parent arithmetic in the reference dimensions.
        return points if self.identity else points * np.diag(self.forward)[:2]

    def native_matrix(self, matrix):
        h = np.asarray(matrix)
        return h if self.identity else self.inverse @ h @ self.forward

    def native_record(self, record):
        """Convert exactly once, after canonical fitting and every QC gate."""
        if 'coordinate_contract' in record:
            raise ValueError('Registration record already converted')
        result = dict(record)
        if 'H_source_to_reference' in result:
            result['H_source_to_reference'] = self.native_matrix(
                result['H_source_to_reference']).tolist()
        if 'stats' in result:
            canonical = copy.deepcopy(result['stats'])
            native = dict(canonical)
            if not self.identity:
                for key in ('holdout_median_px', 'holdout_p75_px',
                            'table_centroid_displacement_px'):
                    if key in native:
                        native[key] *= self.residual_bound_scale
                if 'inlier_span_px' in native:
                    native['inlier_span_px'] = (
                        np.asarray(native['inlier_span_px']) * np.diag(self.inverse)[:2]).tolist()
            result['stats_canonical'] = canonical
            result['stats'] = native
        result['coordinate_contract'] = dict(
            version='g1', native_size=[self.width, self.height],
            fit_space='1920x1080_reference_pixels', matrix_space='native_pixels',
            quality_gates_space='1920x1080_reference_pixels',
            stats_pixel_space='native_pixels; norm residuals are operator-norm upper bounds',
            stats_scale_rotation_space='1920x1080_reference_pixels',
            native_residual_bound_scale=self.residual_bound_scale,
            identity_compatibility=self.identity)
        return result
