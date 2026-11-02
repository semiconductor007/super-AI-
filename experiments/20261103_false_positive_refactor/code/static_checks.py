"""Synthetic contract checks for static_pts_v001; no real labels/predictions."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FILTER = HERE / 'versions/static_pts_v001/participant/pingpang/participant/static_pts_v001/filter.py'
LEGACY = ROOT / 'experiments/20261026_pipeline_generalization_refactor/versions/v002/participant/pingpang/participant/static_revisit_v001/filter.py'
LEGACY_SHA256 = 'd9531a813d44ec9084593e04dda3b53f1d4eecacceb92d3d858b3672b1a01407'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def observation(frame, x=100.0, y=100.0, conf=.9, padding=False):
    return {'observed_frame_id': frame, 'detection': {'x': x, 'y': y, 'conf': conf}, 'center_is_padding': padding}


def fixture():
    pts = [frame / 25.0 for frame in range(151)]
    raw = [observation(frame) for frame in (50, 51, 75, 76, 99, 100)]
    raw.extend([observation(60, x=130), observation(90, x=140)])
    raw.sort(key=lambda row: row['observed_frame_id'])
    events = [{'frame_id': 75, 'x': 100.0, 'y': 100.0, 'source': 'synthetic'}]
    return events, raw, pts


class StaticChecks(unittest.TestCase):
    candidate = None
    legacy = None

    def apply(self, events, raw, pts, width=1920, height=1080):
        return self.candidate.apply_filter(events, raw, width=width, height=height, pts=pts)

    def test_all_old_thresholds_remain_identical(self):
        self.assertEqual(self.candidate.CONFIG, self.legacy.CONFIG)

    def test_uniform_25hz_with_observed_departures_matches_legacy(self):
        events, raw, pts = fixture()
        current, report = self.apply(events, raw, pts)
        legacy, prior = self.legacy.apply_filter(events, raw, width=1920, height=1080, fps=25)
        self.assertEqual(current, legacy)
        self.assertEqual(current, [])
        decision = report['deleted'][0]
        self.assertEqual(decision['member_frames'], prior['deleted'][0]['member_frames'])
        self.assertEqual(decision['old_frame_gap_visits'], 3)
        self.assertEqual(decision['confirmed_away_visits'], 3)
        self.assertEqual([row['qualifying_away_frames'] for row in decision['qualifying_away_transitions']], [[60], [90]])
        self.assertAlmostEqual(decision['span_sec'], 2.0)

    def test_irregular_short_pts_span_does_not_use_average_fps(self):
        events, raw, _ = fixture()
        pts = [0.0]
        for frame in range(1, 151):
            pts.append(pts[-1] + (.006 if frame % 2 else .014))
        final, report = self.apply(events, raw, pts)
        legacy, _ = self.legacy.apply_filter(events, raw, width=1920, height=1080, fps=25)
        self.assertEqual(final, events)
        self.assertEqual(legacy, [])
        self.assertEqual(report['decisions'][0]['reason'], 'insufficient_time_span')
        self.assertAlmostEqual(report['decisions'][0]['span_sec'], .5)

    def test_native_pts_window_excludes_observations_across_long_gap(self):
        events, raw, pts = fixture()
        pts = [time + (3 if frame >= 90 else 0) for frame, time in enumerate(pts)]
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        decision = report['decisions'][0]
        self.assertEqual(decision['window_observation_count'], 5)
        self.assertEqual(decision['member_frames'], [50, 51, 75, 76])
        self.assertEqual(decision['reason'], 'insufficient_component_members')

    def test_missing_and_low_confidence_gaps_are_not_confirmed_visits(self):
        events, raw, pts = fixture()
        for row in raw:
            if row['observed_frame_id'] == 60:
                row['detection'] = None
            if row['observed_frame_id'] == 90:
                row['detection']['conf'] = .74
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        decision = report['decisions'][0]
        self.assertEqual(decision['old_frame_gap_visits'], 3)
        self.assertEqual(decision['confirmed_away_visits'], 1)
        self.assertEqual(len(decision['gap_only_transitions']), 2)
        self.assertEqual(decision['qualifying_away_transitions'], [])

    def test_observation_inside_component_is_not_departure(self):
        events, raw, pts = fixture()
        next(row for row in raw if row['observed_frame_id'] == 60)['detection']['x'] = 102
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        decision = report['decisions'][0]
        self.assertEqual(decision['confirmed_away_visits'], 2)
        self.assertIn(60, decision['member_frames'])

    def test_observed_frame_identity_is_not_shifted(self):
        events, raw, pts = fixture()
        raw = [row for row in raw if row['observed_frame_id'] != 75]
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'missing_event_observation')
        self.assertEqual(report['frame_offset_applied'], 0)

    def test_changed_event_coordinates_cannot_justify_deletion(self):
        events, raw, pts = fixture()
        events[0]['x'] += .01
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'event_is_not_raw_observation')

    def test_missing_nonfinite_duplicate_and_reversed_pts_keep_events(self):
        events, raw, pts = fixture()
        missing = list(pts)
        missing[60] = None
        duplicate = list(pts)
        duplicate[60] = duplicate[59]
        reversed_time = list(pts)
        reversed_time[60] = reversed_time[59] - .01
        infinite = list(pts)
        infinite[60] = float('inf')
        for bad in (None, [], missing, duplicate, reversed_time, infinite, pts[:70]):
            with self.subTest(clock_type=type(bad).__name__, count=len(bad) if isinstance(bad, list) else None):
                final, report = self.apply(events, raw, bad)
                self.assertEqual(final, events)
                self.assertEqual(report['deleted'], [])

    def test_identical_duplicates_do_not_inflate_members(self):
        events, raw, pts = fixture()
        repeated = raw + deepcopy(raw) + deepcopy(raw)
        final, report = self.apply(events, repeated, pts)
        self.assertEqual(final, [])
        self.assertEqual(report['deleted'][0]['member_count'], 6)
        self.assertEqual(report['deleted'][0]['confirmed_away_visits'], 3)
        self.assertEqual(report['observation_stats']['duplicate_rows'], 16)
        too_few = [observation(50), observation(75), observation(100)] * 4
        final, report = self.apply(events, too_few, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'insufficient_window_observations')

    def test_conflicting_center_and_away_duplicates_are_neutral(self):
        events, raw, pts = fixture()
        final, report = self.apply(events, raw + [observation(75, x=101)], pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'conflicting_event_observation')
        final, report = self.apply(events, raw + [observation(60, x=100)], pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['confirmed_away_visits'], 2)
        self.assertEqual(report['observation_stats']['conflicting_frames'], 1)

    def test_padding_never_supplies_center_or_away_evidence(self):
        events, raw, pts = fixture()
        center_raw = deepcopy(raw)
        next(row for row in center_raw if row['observed_frame_id'] == 75)['center_is_padding'] = True
        final, report = self.apply(events, center_raw, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'missing_event_observation')
        next(row for row in raw if row['observed_frame_id'] == 60)['center_is_padding'] = True
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['confirmed_away_visits'], 2)

    def test_oversized_window_keeps_event_before_component_search(self):
        count = 4097
        pts = [frame * .0005 for frame in range(count)]
        raw = [observation(frame) for frame in range(count)]
        events = [{'frame_id': 2048, 'x': 100.0, 'y': 100.0}]
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, events)
        self.assertEqual(report['decisions'][0]['reason'], 'window_observation_limit')
        self.assertEqual(report['decisions'][0]['window_observation_count'], count)
        self.assertNotIn('member_frames', report['decisions'][0])

    def test_dimensions_normalize_identically_without_changing_event_values(self):
        events, raw, pts = fixture()
        for width, height in ((1280, 720), (1266, 720), (960, 1080)):
            with self.subTest(width=width, height=height):
                scaled_events, scaled_raw = deepcopy(events), deepcopy(raw)
                for event in scaled_events:
                    event['x'] *= width / 1920
                    event['y'] *= height / 1080
                for row in scaled_raw:
                    row['detection']['x'] *= width / 1920
                    row['detection']['y'] *= height / 1080
                saved_events, saved_raw = deepcopy(scaled_events), deepcopy(scaled_raw)
                final, report = self.apply(scaled_events, scaled_raw, pts, width, height)
                self.assertEqual(final, [])
                self.assertEqual(report['deleted'][0]['event'], saved_events[0])
                self.assertEqual(report['deleted'][0]['confirmed_away_visits'], 3)
                self.assertEqual(scaled_events, saved_events)
                self.assertEqual(scaled_raw, saved_raw)

    def test_exact_minimum_native_span_and_confidence_are_inclusive(self):
        pts = [frame / 25 for frame in range(101)]
        raw = [observation(frame, conf=.75) for frame in (50, 51, 62, 63, 74, 75)]
        raw.extend([observation(55, x=130, conf=.75), observation(68, x=140, conf=.75)])
        events = [{'frame_id': 62, 'x': 100.0, 'y': 100.0}]
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, [])
        self.assertAlmostEqual(report['deleted'][0]['span_sec'], 1.0)

    def test_bad_event_or_geometry_keeps_values_and_order(self):
        _, raw, pts = fixture()
        events = [{'frame_id': 99, 'x': None, 'y': 100, 'metadata': {'source': 'original'}},
                  {'frame_id': -1, 'x': 100, 'y': 100},
                  {'frame_id': 75.0, 'x': 100, 'y': 100},
                  {'frame_id': True, 'x': 100, 'y': 100},
                  {'frame_id': 75, 'x': 100, 'y': float('inf')}]
        before_events, before_raw = deepcopy(events), deepcopy(raw)
        final, report = self.apply(events, raw, pts)
        self.assertEqual(final, before_events)
        self.assertEqual(events, before_events)
        self.assertEqual(raw, before_raw)
        self.assertEqual(report['deleted'], [])
        for width, height in ((0, 1080), (1920, None), (float('nan'), 1080)):
            with self.subTest(width=width, height=height):
                final, report = self.apply(events, raw, pts, width, height)
                self.assertEqual(final, events)
                self.assertEqual(report['reason'], 'unknown_geometry')

    def test_empty_events_are_neutral(self):
        final, report = self.apply([], None, None, None, None)
        self.assertEqual(final, [])
        self.assertEqual(report['reason'], 'no_events')


def main(run):
    run = Path(run).resolve()
    if not run.is_relative_to((HERE / 'runs').resolve()) or not run.name.startswith('static_checks_'):
        raise ValueError('Check output must stay in this experiment runs/static_checks_*')
    if sha(LEGACY) != LEGACY_SHA256:
        raise ValueError('Frozen legacy control source changed')
    run.mkdir(parents=True, exist_ok=False)
    StaticChecks.candidate = module(FILTER, 'synthetic_static_pts')
    StaticChecks.legacy = module(LEGACY, 'synthetic_static_legacy')
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StaticChecks)
    names = [test.id().split('.')[-1] for test in suite]
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    (run / 'console.log').write_text(output.getvalue(), encoding='utf-8')
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': result.wasSuccessful(),
               'tests_run': result.testsRun, 'test_names': names, 'synthetic_only': True,
               'real_labels_read': False, 'real_predictions_read': False, 'real_cache_evaluated': False,
               'model_inference': 0, 'training': 0, 'ssh': 0,
               'filter_path': FILTER.relative_to(HERE).as_posix(), 'filter_sha256': sha(FILTER),
               'legacy_filter_path': LEGACY.relative_to(ROOT).as_posix(), 'legacy_filter_sha256': sha(LEGACY),
               'test_code_sha256': sha(Path(__file__)),
               'unchanged_legacy_constants': StaticChecks.candidate.CONFIG == StaticChecks.legacy.CONFIG,
               'combined_candidate': 'native PTS windows/span plus confirmed-away visits; no decomposed attribution',
               'failures': [text for _, text in result.failures], 'errors': [text for _, text in result.errors]}
    with (run / 'receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    with (run / 'run_status.json').open('x', encoding='utf-8') as stream:
        json.dump({'exit_code': 0 if result.wasSuccessful() else 1, 'completed': True,
                   'receipt_sha256': sha(run / 'receipt.json')}, stream, indent=2)
        stream.write('\n')
    print(output.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=HERE / 'runs/static_checks_v001')
    main(parser.parse_args().run)
