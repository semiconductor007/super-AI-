"""Synthetic-only boundary checks for the frozen native-time slot features.

This runner imports only the feature helper and reads the frozen method
protocol. It does not open videos, labels, raw caches, predictions or models.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1]
MODULE = EXPERIMENT / 'versions/type_v001/participant/pingpang/participant/candidate_type_v001/features.py'
INIT = MODULE.with_name('__init__.py')
PROTOCOL = EXPERIMENT / 'analysis/type_protocol_v001.json'
spec = importlib.util.spec_from_file_location('candidate_type_features_under_test', MODULE)
feature = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observations(pts, *, confidence=.9):
    return [dict(frame_id=i, x=100.0 + 2 * i, y=50.0 + 3 * i,
                 conf=confidence, pts=t) for i, t in enumerate(pts)]


class FeatureBoundaryChecks(unittest.TestCase):
    def extract(self, rows, center, pts, width=640, height=360):
        result = feature.extract_candidate(rows, center, pts, width, height)
        self.assertEqual(len(result['features']), 45)
        self.assertTrue(all(isinstance(value, float) and math.isfinite(value)
                            for value in result['features']))
        self.assertEqual(len(result['slots']), 9)
        selected = []
        for i, slot in enumerate(result['slots']):
            channels = result['features'][5 * i:5 * i + 5]
            self.assertEqual(channels[0], 1.0 if slot['valid'] else 0.0)
            if not slot['valid']:
                self.assertEqual(channels, [0.0] * 5)
                self.assertIsNone(slot['native_frame'])
                self.assertIsNone(slot['pts'])
            else:
                selected.append(slot['native_frame'])
                self.assertEqual(slot['pts'], pts[slot['native_frame']])
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(result['evidence']['frame_offset_applied'], 0)
        # Reject any NaN/Inf in either the features or audit evidence.
        json.dumps(result, allow_nan=False)
        return result

    def assert_neutral(self, result, reason):
        self.assertFalse(result['eligible'])
        self.assertEqual(result['reason'], reason)
        self.assertEqual(result['features'], [0.0] * 45)

    def test_frozen_protocol_and_feature_order(self):
        contract = json.loads(PROTOCOL.read_text(encoding='utf-8'))['features']
        self.assertEqual(list(feature.TARGET_OFFSETS_SECONDS), contract['target_offsets_seconds'])
        self.assertEqual(feature.MAXIMUM_SLOT_DISTANCE_SECONDS, contract['maximum_slot_distance_seconds'])
        self.assertEqual(feature.OBSERVATION_CONFIDENCE_MINIMUM, contract['observation_confidence_minimum'])
        self.assertEqual(list(feature.PER_SLOT_CHANNELS), contract['per_slot_channels'])
        self.assertEqual(feature.FEATURE_DIM, contract['dimensions'])
        self.assertEqual(len(set(feature.FEATURE_NAMES)), 45)
        self.assertEqual(feature.FEATURE_NAMES[:5], tuple('slot_00_' + channel for channel in contract['per_slot_channels']))
        self.assertEqual(feature.FEATURE_NAMES[-5:], tuple('slot_08_' + channel for channel in contract['per_slot_channels']))

    def test_25hz_dense_known_values(self):
        pts = [i * .04 for i in range(9)]
        result = self.extract(observations(pts), 4, pts, width=100, height=50)
        self.assertTrue(result['eligible'])
        self.assertEqual([s['native_frame'] for s in result['slots']], list(range(9)))
        for actual, expected in zip(result['features'][:5], [1.0, -1.0, -.08, -.24, .9]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(result['features'][20:25], [1.0, 0.0, 0.0, 0.0, .9])
        self.assertAlmostEqual(result['features'][41], 1.0)

    def test_irregular_pts_use_actual_times_without_interpolation(self):
        pts = [0.0, .035, .089, .121, .170, .205, .254, .292, .332]
        result = self.extract(observations(pts), 4, pts)
        self.assertTrue(result['eligible'])
        self.assertEqual([s['native_frame'] for s in result['slots']], list(range(9)))
        self.assertAlmostEqual(result['features'][1], -.170 / .16)
        self.assertAlmostEqual(result['features'][26], .035 / .16)
        self.assertEqual(result['slots'][5]['pts'], .205)
        self.assertNotEqual(result['slots'][5]['pts'], result['slots'][5]['target_pts_seconds'])

    def test_observation_midpoint_prefers_earlier_slot_once(self):
        pts = [0.0, .16, .26]
        result = self.extract(observations(pts), 1, pts)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['slots'][6]['native_frame'], 2)
        self.assertFalse(result['slots'][7]['valid'])
        self.assertEqual(sum(s['native_frame'] == 2 for s in result['slots']), 1)

    def test_slot_midpoint_prefers_earlier_native_frame_no_reassignment(self):
        pts = [0.0, .11, .13, .16, .20]
        result = self.extract(observations(pts), 3, pts)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['slots'][3]['native_frame'], 1)
        self.assertNotIn(2, [s['native_frame'] for s in result['slots']])

    def test_center_exact_identity_and_nearby_observation_not_redistributed(self):
        pts = [0.0, .16, .165, .20]
        rows = observations(pts)
        rows[1]['conf'], rows[2]['conf'] = .75, 1.0
        result = self.extract(rows, 1, pts)
        self.assertEqual(result['slots'][4]['native_frame'], 1)
        self.assertEqual(result['features'][24], .75)
        self.assertNotIn(2, [s['native_frame'] for s in result['slots']])
        self.assertEqual(result['evidence']['noncenter_observations_assigned_to_center_slot'], 1)
        missing = self.extract([row for row in rows if row['frame_id'] != 1], 1, pts)
        self.assert_neutral(missing, 'missing_valid_exact_center')

    def test_distance_20ms_inclusive_and_outside_excluded(self):
        pts = [0.0, .16, .34]
        result = self.extract(observations(pts), 1, pts)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['slots'][8]['native_frame'], 2)
        self.assertAlmostEqual(result['slots'][8]['assignment_distance_seconds'], .02)
        beyond = [0.0, .16, .340001]
        result = self.extract(observations(beyond), 1, beyond)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['reason'], 'missing_right_context')
        self.assertFalse(result['slots'][8]['valid'])

    def test_confidence_boundary_and_no_low_confidence_context(self):
        pts = [0.0, .16, .32]
        rows = observations(pts, confidence=.75)
        self.assertTrue(self.extract(rows, 1, pts)['eligible'])
        rows[2]['conf'] = .749999
        result = self.extract(rows, 1, pts)
        self.assertEqual(result['reason'], 'missing_right_context')
        self.assertEqual(result['evidence']['below_confidence_observations'], 1)
        rows[1]['conf'] = .749999
        self.assert_neutral(self.extract(rows, 1, pts), 'missing_valid_exact_center')

    def test_clip_edges_and_center_only_keep_observed_masks(self):
        pts = [0.0, .04, .08]
        for center, reason in ((0, 'missing_left_context'), (2, 'missing_right_context')):
            result = self.extract(observations(pts), center, pts)
            self.assertFalse(result['eligible'])
            self.assertEqual(result['reason'], reason)
            self.assertEqual(result['slots'][4]['native_frame'], center)
            self.assertEqual(sum(s['valid'] for s in result['slots']), 3)
        result = self.extract(observations([0.0]), 0, [0.0])
        self.assertEqual(result['reason'], 'missing_both_sides')
        self.assertEqual(sum(s['valid'] for s in result['slots']), 1)

    def test_missing_center_is_not_filled_by_neighbor_or_assumed_fps(self):
        pts = [.0, .001, .002, .003, .1, .101]
        rows = observations(pts)
        result = self.extract([row for row in rows if row['frame_id'] != 2], 2, pts)
        self.assert_neutral(result, 'missing_valid_exact_center')
        result = self.extract(rows, 2, pts)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['reason'], 'missing_left_context')
        self.assertEqual(result['slots'][4]['native_frame'], 2)

    def test_native_identity_no_second_offset_and_optional_pts_verified(self):
        pts = [0.0, .08, .16, .24, .32]
        rows = observations(pts)
        result = self.extract(rows, 2, pts)
        self.assertEqual(result['slots'][4]['native_frame'], 2)
        self.assertEqual(result['slots'][4]['pts'], .16)
        without_pts = [{k: v for k, v in row.items() if k != 'pts'} for row in rows]
        self.assertEqual(result, self.extract(without_pts, 2, pts))
        rows[0]['pts'] = .04
        self.assert_neutral(self.extract(rows, 2, pts), 'observation_pts_identity_mismatch')

    def test_invalid_native_clocks_fail_neutral(self):
        cases = [([], 'missing_native_pts'), (None, 'missing_native_pts'),
                 ([0.0, None, .2], 'invalid_native_pts_value'),
                 ([0.0, math.nan, .2], 'invalid_native_pts_value'),
                 ([0.0, math.inf, .2], 'invalid_native_pts_value'),
                 ([0.0, True, .2], 'invalid_native_pts_value'),
                 ([0.0, .1, .1], 'nonincreasing_native_pts'),
                 ([0.0, .2, .1], 'nonincreasing_native_pts')]
        for pts, reason in cases:
            with self.subTest(reason=reason, pts=pts):
                self.assert_neutral(self.extract([], 1, pts), reason)

    def test_invalid_dimensions_and_center_identity_fail_neutral(self):
        pts = [0.0, .16, .32]
        rows = observations(pts)
        for width, height in ((0, 360), (-1, 360), (640, 0), (True, 360),
                              (math.inf, 360), (640, math.nan), ('640', 360)):
            with self.subTest(width=width, height=height):
                self.assert_neutral(self.extract(rows, 1, pts, width, height), 'invalid_dimensions')
        for center in (-1, 1.0, True, 3, None):
            with self.subTest(center=center):
                self.assert_neutral(self.extract(rows, center, pts), 'invalid_center_native_frame')

    def test_identical_duplicates_dedup_and_conflicts_never_supply_context(self):
        pts = [0.0, .16, .32]
        rows = observations(pts)
        baseline = self.extract(rows, 1, pts)
        result = self.extract(rows + copy.deepcopy(rows), 1, pts)
        self.assertEqual(result['features'], baseline['features'])
        self.assertEqual(result['slots'], baseline['slots'])
        self.assertEqual(result['evidence']['duplicate_rows'], 3)
        conflict = dict(rows[0], x=999)
        result = self.extract(rows + [conflict], 1, pts)
        self.assertEqual(result['reason'], 'missing_left_context')
        self.assertEqual(result['evidence']['conflicting_native_frames'], [0])
        conflict = dict(rows[1], y=999)
        self.assert_neutral(self.extract(rows + [conflict], 1, pts), 'conflicting_exact_center')

    def test_malformed_observations_are_not_valid_support(self):
        pts = [0.0, .16, .32]
        rows = observations(pts)
        malformed = [None, {}, dict(rows[0], frame_id=-1), dict(rows[0], frame_id=True),
                     dict(rows[0], frame_id=3), dict(rows[0], frame_id=.0)]
        baseline = self.extract(rows, 1, pts)
        result = self.extract(rows + malformed, 1, pts)
        self.assertEqual(result['features'], baseline['features'])
        self.assertEqual(result['evidence']['invalid_frame_rows'], len(malformed))
        for invalid in (None, math.nan, math.inf, True):
            bad = copy.deepcopy(rows)
            bad[0]['x'] = invalid
            with self.subTest(value=invalid):
                self.assertEqual(self.extract(bad, 1, pts)['reason'], 'missing_left_context')

    def test_coordinate_scaling_translation_and_time_origin_invariance(self):
        pts = [0.0, .035, .089, .121, .170, .205, .254, .292, .332]
        rows = observations(pts)
        baseline = self.extract(rows, 4, pts, width=640, height=360)
        transformed = [dict(row, x=2 * row['x'] + 15, y=3 * row['y'] - 23) for row in rows]
        scaled = self.extract(transformed, 4, pts, width=1280, height=1080)
        self.assertEqual(scaled['features'], baseline['features'])
        shifted_pts = [value + 100 for value in pts]
        shifted_rows = [dict(row, pts=shifted_pts[row['frame_id']]) for row in rows]
        shifted = self.extract(shifted_rows, 4, shifted_pts)
        self.assertEqual([s['native_frame'] for s in baseline['slots']], [s['native_frame'] for s in shifted['slots']])
        for before, after in zip(baseline['features'], shifted['features']):
            self.assertAlmostEqual(before, after, places=11)

    def test_forbidden_metadata_cannot_change_features_or_leak_to_evidence(self):
        pts = [0.0, .16, .32]
        rows = observations(pts)
        keys = json.loads(PROTOCOL.read_text(encoding='utf-8'))['features']['forbidden']
        baseline = self.extract(rows, 1, pts)
        decorated = [dict(row, **{key: 'SYNTHETIC_FORBIDDEN_VALUE' for key in keys}) for row in rows]
        result = self.extract(decorated, 1, pts)
        self.assertEqual(result, baseline)
        self.assertNotIn('SYNTHETIC_FORBIDDEN_VALUE', json.dumps(result))

    def test_input_order_and_immutability(self):
        pts = [0.0, .11, .13, .16, .20]
        rows = observations(pts)
        original_rows, original_pts = copy.deepcopy(rows), list(pts)
        baseline = self.extract(rows, 3, pts)
        self.assertEqual(self.extract(list(reversed(rows)), 3, pts), baseline)
        self.assertEqual(rows, original_rows)
        self.assertEqual(pts, original_pts)

    def test_no_context_and_nonfinite_arithmetic_stay_finite(self):
        pts = [0.0, .16, .32]
        self.assert_neutral(self.extract(None, 1, pts), 'missing_valid_exact_center')
        rows = observations(pts)
        rows[0]['x'], rows[1]['x'] = 1e308, -1e308
        self.assert_neutral(self.extract(rows, 1, pts), 'nonfinite_feature_arithmetic')


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_names = []

    def startTest(self, test):
        self.test_names.append(test.id().split('.')[-1])
        super().startTest(test)


def main():
    output = EXPERIMENT / 'runs/feature_checks_v001'
    if output.exists():
        raise FileExistsError(f'Preserve previous test output: {output}')
    output.mkdir(parents=True)
    started = time.time()
    before = dict(features_sha256=sha256(MODULE), init_sha256=sha256(INIT),
                  checks_sha256=sha256(Path(__file__)), protocol_sha256=sha256(PROTOCOL))
    with (output / 'console.log').open('w', encoding='utf-8') as log:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FeatureBoundaryChecks)
        result = unittest.TextTestRunner(stream=log, verbosity=2, resultclass=RecordedResult).run(suite)
    after = dict(features_sha256=sha256(MODULE), init_sha256=sha256(INIT),
                 checks_sha256=sha256(Path(__file__)), protocol_sha256=sha256(PROTOCOL))
    receipt = dict(schema='synthetic-native-slot45-checks-v001', passed=result.wasSuccessful() and before == after,
                   tests_run=result.testsRun, test_names=result.test_names, failures=len(result.failures), errors=len(result.errors),
                   source_hashes_unchanged=before == after, **after,
                   feature_dimension=feature.FEATURE_DIM, feature_names=list(feature.FEATURE_NAMES),
                   started_unix=started, elapsed_seconds=time.time() - started,
                   scope='Synthetic observations only; no media, labels, cached observations, predictions or models were read',
                   command='python -B code/feature_checks.py',
                   notes='Floating time comparisons use a fixed 1e-12 second numerical epsilon; no fitted thresholds.')
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: receipt[key] for key in ('passed', 'tests_run', 'failures', 'errors', 'features_sha256', 'protocol_sha256')}, indent=2))
    if not receipt['passed']:
        print((output / 'console.log').read_text(encoding='utf-8'))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
