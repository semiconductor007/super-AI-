"""Synthetic contract checks; no torch/torchvision/PyAV import or inference."""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1]
PROBE = EXPERIMENT / 'code/pose_probe.py'
PROTOCOL = EXPERIMENT / 'analysis/pose_protocol_v001.json'
OFFICIAL = EXPERIMENT / 'cache/official_torchvision_0_16_2/keypoint_rcnn.py'
spec = importlib.util.spec_from_file_location('pose_probe_contract', PROBE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
HEAVY_IMPORTS_BEFORE = sorted(set(sys.modules) & {'torch', 'torchvision', 'av', 'numpy'})


def fixture():
    videos, candidates, images = [], [], {}
    for number, vid in enumerate(('synthetic_a', 'synthetic_b')):
        video = dict(video_id=vid, camera_family='family_' + str(number), width=2, height=2,
                     frame_count=3, pts_seconds=[0.0, .071, .20],
                     media_path=f'synthetic/videos/{vid}.mp4', media_sha256='a' * 64)
        videos.append(video)
        for frame in (0, 2):
            payload = bytes([number * 20 + frame]) * 12
            images[(vid, frame)] = payload
            candidates.append(dict(candidate_id=f'{vid}:{frame}', video_id=vid,
                                   camera_family=video['camera_family'], media_path=video['media_path'],
                                   media_sha256=video['media_sha256'], width=2, height=2,
                                   native_frame_id=frame, pts_seconds=video['pts_seconds'][frame],
                                   raw_ball_input_frame_id=frame + 1, ball=dict(x=1., y=1., conf=.75),
                                   rgb_sha256=hashlib.sha256(payload).hexdigest()))
    smoke = [min([row for row in candidates if row['video_id'] == video['video_id']],
                 key=lambda row: hashlib.sha256(row['candidate_id'].encode()).hexdigest())['candidate_id'] for video in videos]
    manifest = dict(schema='synthetic-pose-input-v1', candidate_count=4, videos=videos, candidates=candidates,
                    allowed_video_ids=[v['video_id'] for v in videos], protected_video_ids=['protected_unused'],
                    smoke_candidate_ids=smoke,
                    remaining_candidate_ids=[row['candidate_id'] for row in candidates if row['candidate_id'] not in smoke])
    def decoder(video, wanted):
        for frame, timestamp in enumerate(video['pts_seconds']):
            yield dict(frame_id=frame, pts_seconds=timestamp, width=2, height=2,
                       rgb=images.get((video['video_id'], frame)) if frame in wanted else None)
    return manifest, decoder


def pose(count=2):
    # Deliberately includes low person scores and negative raw keypoint scores:
    # no post-model quality threshold may silently prune these synthetic rows.
    raw = dict(boxes=[[0., 0., 1., 1.] for _ in range(count)], labels=[1] * count,
               scores=[.00001] * count,
               keypoints=[[[.2, .4, -2.] for _ in range(17)] for _ in range(count)],
               keypoints_scores=[[-.5] * 17 for _ in range(count)])
    shapes = dict(boxes=[count, 4], labels=[count], scores=[count],
                  keypoints=[count, 17, 3], keypoints_scores=[count, 17])
    return dict(raw=raw, shapes=shapes, model_call_seconds=.01, prepare_seconds=.001)


def metrics():
    return dict(prepare_seconds=0., decode_seconds=0., model_call_seconds=0., output_seconds=0., decoded_frames=0)


class PoseContractChecks(unittest.TestCase):
    def admit(self, manifest):
        return probe.validate_manifest(manifest, expected_count=4, expected_smoke=2, expected_videos=2)

    def test_lazy_import_has_no_heavy_dependencies(self):
        self.assertEqual(HEAVY_IMPORTS_BEFORE, [])
        self.assertEqual(sorted(set(sys.modules) & {'torch', 'torchvision', 'av', 'numpy'}), [])

    def test_frozen_protocol_and_official_constructor_defaults(self):
        protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
        self.assertEqual(probe.FROZEN_WEIGHT_SHA256, protocol['model']['sha256'])
        self.assertEqual(probe.EXPECTED_CANDIDATES, protocol['candidate_count'])
        self.assertEqual(probe.KEYPOINT_NAMES[9:11], ('left_wrist', 'right_wrist'))
        tree = ast.parse(OFFICIAL.read_text(encoding='utf-8'))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'KeypointRCNN')
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '__init__')
        defaults = {arg.arg: ast.literal_eval(value) for arg, value in zip(init.args.args[-len(init.args.defaults):], init.args.defaults)}
        self.assertTrue(all(defaults[key] == value for key, value in probe.CONSTRUCTOR_DEFAULTS.items()))

    def test_runtime_torchvision_version_gate(self):
        for version in ('0.16.2', '0.16.2+cu118'):
            probe.validate_torchvision_version(version)
        for version in ('0.16.1', '0.17.0', '0.16.2.dev1', 'unknown', '', None):
            with self.subTest(version=version), self.assertRaises(ValueError):
                probe.validate_torchvision_version(version)

    def test_resolved_parameters_match_protocol_and_each_drift_is_rejected(self):
        inference = json.loads(PROTOCOL.read_text(encoding='utf-8'))['inference']
        expected = probe.EXPECTED_EFFECTIVE_DEFAULTS
        self.assertEqual(expected, {key: inference[key] for key in expected})
        probe.validate_effective_defaults(copy.deepcopy(expected))
        for key, value in expected.items():
            with self.subTest(parameter=key):
                missing = copy.deepcopy(expected)
                del missing[key]
                with self.assertRaisesRegex(ValueError, key):
                    probe.validate_effective_defaults(missing)
                changed = copy.deepcopy(expected)
                if isinstance(value, list):
                    changed[key][0] += .01
                else:
                    changed[key] += .01
                with self.assertRaisesRegex(ValueError, key):
                    probe.validate_effective_defaults(changed)

    def test_native_identity_and_smoke_partition_valid(self):
        manifest, _ = fixture()
        videos, candidates = self.admit(manifest)
        self.assertEqual(len(videos), 2)
        self.assertEqual(len(candidates), 4)
        self.assertEqual(candidates['synthetic_a:0']['raw_ball_input_frame_id'], 1)
        self.assertEqual(candidates['synthetic_a:2']['pts_seconds'], .2)

    def test_policy_count_duplicates_and_raw_offset_rejected(self):
        manifest, _ = fixture()
        mutations = [lambda m: m['allowed_video_ids'].append('protected_unused'),
                     lambda m: m['videos'][0].update(video_id='protected_unused'),
                     lambda m: m['candidates'].append(copy.deepcopy(m['candidates'][0])),
                     lambda m: m['candidates'][0].update(raw_ball_input_frame_id=0),
                     lambda m: m['candidates'][0].update(candidate_id='synthetic_a:1'),
                     lambda m: m['candidates'][0].update(pts_seconds=.01),
                     lambda m: m['candidates'][1].update(**m['candidates'][0])]
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                changed = copy.deepcopy(manifest)
                mutate(changed)
                with self.assertRaises(ValueError):
                    self.admit(changed)

    def test_smoke_selection_not_rechosen_or_duplicated(self):
        manifest, _ = fixture()
        changed = copy.deepcopy(manifest)
        changed['smoke_candidate_ids'].reverse()
        with self.assertRaises(ValueError):
            self.admit(changed)
        changed = copy.deepcopy(manifest)
        changed['remaining_candidate_ids'][0] = changed['smoke_candidate_ids'][0]
        with self.assertRaises(ValueError):
            self.admit(changed)

    def test_missing_and_invalid_native_clocks_rejected(self):
        manifest, _ = fixture()
        for pts in ([0., .1], [0., .1, .1], [0., .2, .1], [0., math.nan, .2], [0., None, .2]):
            with self.subTest(pts=pts):
                changed = copy.deepcopy(manifest)
                changed['videos'][0]['pts_seconds'] = pts
                with self.assertRaises(ValueError):
                    self.admit(changed)

    def test_contained_remote_mapping_and_full_sha_validation(self):
        path = probe.native_media_path(EXPERIMENT, 'synthetic_a')
        self.assertEqual(path, EXPERIMENT / 'videos/synthetic_a.mp4')
        for vid in ('../escape', 'a/b', 'a\\b', 'C:drive'):
            with self.assertRaises(ValueError):
                probe.native_media_path(EXPERIMENT, vid)
        with tempfile.TemporaryDirectory(dir=EXPERIMENT) as temporary:
            file = Path(temporary) / 'payload'
            file.write_bytes(b'synthetic')
            expected = hashlib.sha256(b'synthetic').hexdigest()
            self.assertEqual(probe.checked_file(file, expected), expected)
            for digest in (expected[:8], 'b' * 64):
                with self.assertRaises(ValueError):
                    probe.checked_file(file, digest)

    def test_full_input_precheck_including_non_candidate_pts(self):
        manifest, decoder = fixture()
        report = probe.prevalidate_inputs(manifest, decoder, metrics())
        self.assertTrue(report['passed'])
        self.assertEqual(report['model_calls'], 0)
        self.assertEqual(report['candidates_rgb_verified'], 4)
        def bad_decoder(video, wanted):
            for frame in decoder(video, wanted):
                if frame['frame_id'] == 1:
                    frame['pts_seconds'] += .001
                yield frame
        with self.assertRaisesRegex(ValueError, 'PTS mismatch'):
            probe.prevalidate_inputs(manifest, bad_decoder, metrics())

    def test_precheck_bad_rgb_or_truncated_decode_stops_before_model(self):
        manifest, decoder = fixture()
        changed = copy.deepcopy(manifest)
        changed['candidates'][-1]['rgb_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'RGB SHA mismatch'):
            probe.prevalidate_inputs(changed, decoder, metrics())
        def short(video, wanted):
            for frame in decoder(video, wanted):
                if frame['frame_id'] < 2:
                    yield frame
        with self.assertRaisesRegex(ValueError, 'frame count mismatch'):
            probe.prevalidate_inputs(manifest, short, metrics())

    def test_two_phase_no_repeat_retains_every_raw_person(self):
        manifest, decoder = fixture()
        self.admit(manifest)
        calls, output, claims = [], [], []
        ledger = probe.InvocationLedger([row['candidate_id'] for row in manifest['candidates']], claims.append)
        def infer(rgb):
            calls.append(rgb)
            return pose()
        timing = metrics()
        probe.process_phase(manifest, 'smoke', decoder, infer, ledger, output.append, timing)
        self.assertEqual([row['candidate_id'] for row in output], manifest['smoke_candidate_ids'])
        probe.process_phase(manifest, 'remaining', decoder, infer, ledger, output.append, timing)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(ledger.claimed), 4)
        self.assertEqual(ledger.completed, ledger.allowed)
        self.assertEqual(len(claims), 4)
        self.assertTrue(all(row['person_count'] == 2 and row['raw'] == pose()['raw'] for row in output))
        self.assertEqual(timing['decoded_frames'], 12)  # Repeated decoding, never repeated inference.
        self.assertAlmostEqual(timing['model_call_seconds'], .04)
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            probe.process_phase(manifest, 'smoke', decoder, infer, ledger, output.append, timing)
        self.assertEqual(len(calls), 4)

    def test_failed_model_claim_cannot_be_retried(self):
        ledger = probe.InvocationLedger(['synthetic:1'])
        ledger.claim('synthetic:1', 'smoke')
        self.assertEqual(ledger.completed, set())
        with self.assertRaises(ValueError):
            ledger.claim('synthetic:1', 'remaining')
        with self.assertRaises(ValueError):
            ledger.claim('unplanned:1', 'smoke')

    def test_empty_person_output_is_schema_valid(self):
        result = pose(0)
        self.assertEqual(probe.validate_pose_output(result['raw'], result['shapes']), 0)

    def test_invalid_output_shape_or_nonfinite_fails_not_filtered(self):
        changes = [lambda p: p['raw']['scores'].pop(),
                   lambda p: p['raw']['keypoints'][0].pop(),
                   lambda p: p['raw']['keypoints_scores'][0].pop(),
                   lambda p: p['raw']['keypoints'][0][0].__setitem__(0, math.nan),
                   lambda p: p['shapes'].__setitem__('keypoints', [2, 16, 3]),
                   lambda p: p['raw'].__delitem__('keypoints_scores')]
        for index, change in enumerate(changes):
            result = pose()
            change(result)
            with self.subTest(case=index), self.assertRaises(ValueError):
                probe.validate_pose_output(result['raw'], result['shapes'])

    def test_official_equivalent_assembly_strict_no_download_no_forward(self):
        actions = []
        class FakeModel:
            def load_state_dict(self, state, *, strict):
                actions.append(('load_state_dict', state, strict))
                return SimpleNamespace(missing_keys=[], unexpected_keys=[])
            def eval(self):
                actions.append(('eval',))
                return self
            def to(self, device):
                actions.append(('to', device))
                return self
        def resnet(**kwargs):
            self.assertEqual(kwargs, dict(weights=None, norm_layer='FrozenBN'))
            actions.append(('resnet',))
            return 'backbone'
        def extractor(backbone, layers):
            self.assertEqual((backbone, layers), ('backbone', 3))
            return 'fpn'
        def constructor(backbone, **kwargs):
            self.assertEqual(backbone, 'fpn')
            self.assertEqual(kwargs, dict(num_classes=2, num_keypoints=17, **probe.CONSTRUCTOR_DEFAULTS))
            return FakeModel()
        def load(path, **kwargs):
            self.assertEqual(kwargs, dict(map_location='cpu', weights_only=True))
            return 'state'
        def eps(model, value):
            actions.append(('eps', value))
        probe.assemble_model(SimpleNamespace(load=load), resnet, extractor, constructor,
                             'FrozenBN', eps, 'synthetic.pth', 'cuda:0')
        self.assertEqual(actions, [('resnet',), ('load_state_dict', 'state', True), ('eps', 0.), ('eval',), ('to', 'cuda:0')])

    def test_existing_output_refused_and_failed_state_preserved(self):
        with tempfile.TemporaryDirectory(dir=EXPERIMENT) as temporary:
            root = Path(temporary)
            marker = root / 'untouched'
            marker.write_text('keep', encoding='utf-8')
            argv = ['--manifest', 'absent', '--manifest-sha256', 'a' * 64, '--weights', 'absent',
                    '--weights-sha256', 'b' * 64, '--native-root', str(root), '--output', str(root)]
            with self.assertRaises(FileExistsError):
                probe.main(argv)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
            output = root / 'failed'
            output.mkdir()
            args = SimpleNamespace(manifest=str(root / 'missing'), manifest_sha256='a' * 64)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(probe.run_probe(args, output), 1)
            status = json.loads((output / 'run_status.json').read_text())
            self.assertEqual(status['state'], 'failed')
            self.assertEqual(status['claimed_model_calls'], 0)
            self.assertEqual((output / 'exit_code.txt').read_text().strip(), '1')


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_names = []
    def startTest(self, test):
        self.test_names.append(test.id().split('.')[-1])
        super().startTest(test)


def main():
    output = EXPERIMENT / 'runs/pose_checks_v002'
    output.mkdir(parents=True, exist_ok=False)
    before = probe.sha256(PROBE)
    start = time.perf_counter()
    with (output / 'console.log').open('x', encoding='utf-8') as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2, resultclass=RecordedResult).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(PoseContractChecks))
    receipt = dict(passed=result.wasSuccessful() and before == probe.sha256(PROBE), tests_run=result.testsRun,
                   test_names=result.test_names, failures=len(result.failures), errors=len(result.errors),
                   probe_sha256=probe.sha256(PROBE), checks_sha256=probe.sha256(__file__),
                   protocol_sha256=probe.sha256(PROTOCOL), official_source_sha256=probe.sha256(OFFICIAL),
                   source_unchanged=before == probe.sha256(PROBE), elapsed_seconds=time.perf_counter() - start,
                   heavy_modules_imported=sorted(set(sys.modules) & {'torch', 'torchvision', 'av', 'numpy'}),
                   real_model_calls=0, server_connection=False,
                   scope='Synthetic contract and official-source AST checks only; real CUDA/load/torchvision compatibility not tested')
    probe.dump_json(output / 'receipt.json', receipt)
    print(json.dumps({key: receipt[key] for key in ('passed', 'tests_run', 'failures', 'errors', 'probe_sha256')}, indent=2))
    if not receipt['passed']:
        print((output / 'console.log').read_text(encoding='utf-8'))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
