"""Synthetic boundary checks only; no real predictions or video decoding."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import unittest

import reuse_prepare as prepare


def fixture(count=20):
    pts = [0.0]
    for index in range(1, count):
        pts.append(round(pts[-1] + (0.01, 0.017, 0.04)[index % 3], 6))
    source = {'clip_id': 'synthetic', 'source_video_id': 'synthetic', 'frame_count': count,
              'pts_seconds': pts, 'media_sha256': 'a' * 64, 'camera_family': 'synthetic_family',
              'width': 100, 'height': 60, 'source_pts_gaps': []}
    row = {'video_id': 'synthetic', 'source_sha256': 'a' * 64, 'num_frames': count,
           'frame_index_base': 0, 'frame_order': 'decoded_presentation_order',
           'frame_width': 100, 'frame_height': 60,
           'time_axis': {'timestamps_source': 'original_decoded_pts', 'time_base': '1/1000000',
                         'first_frame_pts_seconds': pts[0], 'last_frame_pts_seconds': pts[-1]},
           'annotation_status': 'completed_with_review_candidates',
           'annotation_provenance': {'complete_video_pass_done': True,
                                     'training_video_reviewed_frame_interval': [0, count - 1]},
           'events': [], 'other_contacts_and_uncertainties': []}
    return row, source


def event(source, name, lo, hi, **changes):
    times = [source['pts_seconds'][lo], source['pts_seconds'][hi]]
    value = {'event_id': name, 'event_type': 'landing', 'frame_interval': [lo, hi],
             'pts_interval': [round(t * 1000000) for t in times], 'time_base': '1/1000000',
             'timestamp_interval_seconds': times, 'relative_timestamp_interval_seconds': times,
             'event_existence_confidence': 'high', 'needs_event_review': False, 'phase': 'rally'}
    value.update(changes)
    return value


def unknown_frames(clip):
    return set().union(*(prepare.interval_frames(part['frame_interval']) for part in clip['partition']
                         if part['state'] == 'unknown')) if any(part['state'] == 'unknown' for part in clip['partition']) else set()


class ReuseBoundaryChecks(unittest.TestCase):
    run_path = None
    evaluator = None

    def build(self, row, source):
        clip, audit = prepare.build_clip(row, source)
        self.evaluator.validate_timeline({'clips': [clip]})
        return clip, audit

    def test_two_completion_schemas_and_no_expert_requirement(self):
        row, source = fixture()
        row['annotation_provenance']['human_expert_validated'] = False
        row['annotation_provenance']['final_training_ready'] = False
        clip, _ = self.build(row, source)
        self.assertFalse(unknown_frames(clip))
        self.assertEqual(clip['completion_claim']['mapping'], 'explicit_complete_video_pass')
        row['annotation_provenance'] = {'reviewed_video_span': [0, 19]}
        clip, _ = self.build(row, source)
        self.assertFalse(unknown_frames(clip))
        self.assertEqual(clip['completion_claim']['mapping'], 'reviewed_video_span')

    def test_incomplete_or_contradictory_claim_is_not_negative_coverage(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 6, 8)]
        row['annotation_provenance']['reviewed_video_span'] = [0, 18]
        clip, _ = self.build(row, source)
        self.assertEqual(unknown_frames(clip), set(range(20)))
        self.assertFalse(clip['events'])
        self.assertEqual(clip['partial_positive_diagnostics'][0]['frame_interval'], [6, 8])

    def test_native_first_last_frame_and_nonuniform_pts_are_identity(self):
        row, source = fixture()
        row['events'] = [event(source, 'first', 0, 0), event(source, 'last', 19, 19)]
        clip, _ = self.build(row, source)
        self.assertEqual([x['frame_interval'] for x in clip['events']], [[0, 0], [19, 19]])
        self.assertEqual(clip['events'][1]['pts_interval_seconds'], [source['pts_seconds'][19]] * 2)
        self.assertNotEqual(source['pts_seconds'][19], 19 / 25)

    def test_all_declared_exclusion_reasons_mask_whole_intervals(self):
        row, source = fixture()
        row['events'] = [event(source, 'medium', 1, 2, event_existence_confidence='medium'),
                         event(source, 'review', 4, 5, needs_event_review=True),
                         event(source, 'post', 8, 9, phase='post_rally'),
                         event(source, 'none', 11, 12, phase=None),
                         event(source, 'missing', 15, 16)]
        del row['events'][-1]['phase']
        clip, _ = self.build(row, source)
        self.assertEqual(unknown_frames(clip), {1, 2, 4, 5, 8, 9, 11, 12, 15, 16})
        self.assertFalse(clip['events'])

    def test_literal_unknown_phase_keeps_high_existence_event(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 5, 7, phase='unknown')]
        clip, _ = self.build(row, source)
        self.assertEqual(len(clip['events']), 1)
        self.assertFalse(unknown_frames(clip))

    def test_other_contact_masks_even_when_confidence_high(self):
        row, source = fixture()
        row['other_contacts_and_uncertainties'] = [event(source, 'net', 5, 7, event_type='net_contact')]
        clip, _ = self.build(row, source)
        self.assertEqual(unknown_frames(clip), {5, 6, 7})
        self.assertFalse(clip['events'])

    def test_chain_overlap_closes_to_fixed_point_without_cropping(self):
        row, source = fixture()
        row['events'] = [event(source, 'A', 0, 2), event(source, 'B', 2, 4),
                         event(source, 'C', 4, 6), event(source, 'clear', 10, 12)]
        row['other_contacts_and_uncertainties'] = [event(source, 'U', 6, 7)]
        clip, audit = self.build(row, source)
        self.assertEqual(unknown_frames(clip), set(range(8)))
        self.assertEqual(audit['closure_rounds'], 3)
        self.assertEqual([e['frame_interval'] for e in clip['events']], [[10, 12]])
        self.assertIn([0, 2], [e['frame_interval'] for e in clip['partial_positive_diagnostics']])
        self.assertIn([4, 6], [e['frame_interval'] for e in clip['partial_positive_diagnostics']])

    def test_unmapped_uncertainty_closes_entire_video(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 5, 7)]
        row['other_contacts_and_uncertainties'] = [{'event_id': 'U', 'event_type': 'unknown'}]
        clip, audit = self.build(row, source)
        self.assertEqual(unknown_frames(clip), set(range(20)))
        self.assertFalse(clip['events'])
        self.assertEqual(audit['unknown_sources'][0]['frame_interval'], [0, 19])

    def test_out_of_bounds_source_event_is_unmapped_not_clamped(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 0, 1, frame_interval=[-1, 1])]
        clip, _ = self.build(row, source)
        self.assertEqual(unknown_frames(clip), set(range(20)))
        self.assertEqual(clip['partial_positive_diagnostics'][0]['source_frame_interval'], [-1, 1])

    def test_media_identity_and_time_shift_are_rejected(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 1, 3)]
        changed = deepcopy(row)
        changed['source_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            prepare.build_clip(changed, source)
        changed = deepcopy(row)
        changed['events'][0]['pts_interval'][0] += 1000
        with self.assertRaisesRegex(ValueError, 'PTS mismatch'):
            prepare.build_clip(changed, source)

    def test_unknown_predictions_excluded_and_one_event_cannot_take_two_predictions(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 5, 7), event(source, 'U', 12, 13, needs_event_review=True)]
        clip, _ = self.build(row, source)
        predictions = [{'clip_id': 'synthetic', 'native_frame_id': frame, 'pts_seconds': source['pts_seconds'][frame]}
                       for frame in (5, 7, 12, 19)]
        result = self.evaluator.evaluate({'clips': [clip]}, predictions, 0)
        self.assertEqual(result['metrics_on_evaluable_regions'], {'tp': 1, 'fp': 2, 'fn': 0, 'precision': 1/3, 'recall': 1.0, 'f1': 0.5})
        self.assertEqual(result['unknown_excluded_predictions'], 1)
        self.assertEqual(result['event_outcomes'][2]['assessment'], 'unknown_excluded')

    def test_tolerance_does_not_include_prediction_inside_unknown(self):
        row, source = fixture()
        row['events'] = [event(source, 'B', 5, 5)]
        row['other_contacts_and_uncertainties'] = [event(source, 'U', 6, 6)]
        clip, _ = self.build(row, source)
        prediction = {'clip_id': 'synthetic', 'native_frame_id': 6, 'pts_seconds': source['pts_seconds'][6]}
        result = self.evaluator.evaluate({'clips': [clip]}, [prediction], .040)
        self.assertEqual(result['metrics_on_evaluable_regions']['tp'], 0)
        self.assertEqual(result['unknown_excluded_predictions'], 1)

    def test_protected_request_refused_before_file_open(self):
        inventory = prepare.import_file(prepare.ROOT / prepare.EXPECTED_PATHS['inventory_tool'], 'reuse_test_inventory')
        with self.assertRaisesRegex(ValueError, 'protected'):
            inventory.allowed_records(self.run_path / 'does_not_exist.json', {'denied'}, {'denied'}, {'allowed', 'denied'})

    def test_only_allowed_json_slice_is_parsed(self):
        inventory = prepare.import_file(prepare.ROOT / prepare.EXPECTED_PATHS['inventory_tool'], 'reuse_test_inventory')
        raw = ('{\n  "videos": [\n    {\n      "video_id": "allowed",\n      "value": 1\n    },\n'
               '    {\n      "video_id": "denied",\n      "value": NOT_VALID_JSON\n    }\n  ]\n}\n')
        path = self.run_path / 'synthetic_mixed_records.json'
        path.write_text(raw, encoding='utf-8')
        rows = inventory.allowed_records(path, {'allowed'}, {'denied'}, {'allowed', 'denied'})
        self.assertEqual(rows, {'allowed': {'video_id': 'allowed', 'value': 1}})


def main(run):
    run = Path(run).resolve()
    prepare.require(run.is_relative_to((prepare.HERE / 'runs').resolve()) and run.name.startswith('reuse_'), 'Invalid check output path')
    run.mkdir(parents=True, exist_ok=False)
    ReuseBoundaryChecks.run_path = run
    ReuseBoundaryChecks.evaluator = prepare.evaluator_module()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReuseBoundaryChecks)
    test_names = [test.id().split('.')[-1] for test in suite]
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    (run / 'console.log').write_text(output.getvalue(), encoding='utf-8')
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'synthetic_only': True,
               'real_predictions_read': False, 'protected_source_records_parsed': 0,
               'tests_run': result.testsRun, 'passed': result.wasSuccessful(), 'test_names': test_names,
               'failures': [text for _, text in result.failures], 'errors': [text for _, text in result.errors],
               'prepare_code_sha256': prepare.sha(prepare.HERE / 'code/reuse_prepare.py'),
               'test_code_sha256': prepare.sha(Path(__file__)), 'evaluator_sha256': prepare.EXPECTED_EVALUATOR}
    prepare.save(run / 'receipt.json', receipt)
    prepare.save(run / 'run_status.json', {'exit_code': 0 if result.wasSuccessful() else 1, 'completed': True,
                                         'receipt_sha256': prepare.sha(run / 'receipt.json')})
    print(output.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=prepare.HERE / 'runs/reuse_checks_v001')
    main(parser.parse_args().run)
