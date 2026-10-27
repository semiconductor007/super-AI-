"""Real CPU SIFT/LK on synthetic images plus coordinate/feature contract checks."""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace

import cv2
import numpy as np


def package(name, path):
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    exp = a.workspace / 'experiments/20261026_pipeline_generalization_refactor'
    old = a.workspace / 'experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant'
    new = exp / 'versions/v001/participant/pingpang/participant'
    package('g1_old', old)
    package('g1_new', new)
    old_stream = importlib.import_module('g1_old.z_auto_v001.streaming')
    new_stream = importlib.import_module('g1_new.z_auto_v001.streaming')
    old_engine = importlib.import_module('g1_old.z_auto_v001.engine')
    new_engine = importlib.import_module('g1_new.z_auto_v001.engine')
    Coordinates = importlib.import_module('g1_new.z_auto_v001.coordinates').RegistrationCoordinates
    cfg = json.loads((old / 'z_auto_v001/motion_config.json').read_text())
    checks = []

    def check(name, condition, **details):
        assert condition, name
        checks.append(dict(case=name, passed=True, **details))

    def legacy_fields(row):
        return {k: v for k, v in row.items() if k not in ('stats_canonical', 'coordinate_contract')}

    cv2.setNumThreads(1)
    rng = np.random.default_rng(26027)
    reference = cv2.GaussianBlur(rng.integers(0, 256, (540, 960), dtype=np.uint8), (3, 3), 0)
    current = cv2.warpAffine(reference, np.array([[1., 0., 8.], [0., 1., 4.]]), (960, 540))
    table = np.zeros((13, 2), float)
    table[[0, 1, 4, 5]] = [[600, 300], [1200, 300], [600, 800], [1200, 800]]
    original = old_stream.RegistrationKernel(reference, 0, table, cfg)
    updated = new_stream.RegistrationKernel(reference, 0, table, cfg)
    check('1080p_mask_exact', np.array_equal(original.mask, updated.mask))
    old_r, new_r = original.one(1, current), updated.one(1, current)
    check('real_sift_1080p_legacy_fields_exact', old_r == legacy_fields(new_r), status=new_r['status'])
    check('real_sift_synthetic_translation_accepted', new_r['status'] == 'accepted')
    check('sift_reference_identity_exact', original.one(0, reference) == legacy_fields(updated.one(0, reference)))
    old_lk = old_stream.LKRegistrationKernel(original, reference)
    new_lk = new_stream.LKRegistrationKernel(updated, reference)
    old_r_lk, new_r_lk = old_lk.one(1, current), new_lk.one(1, current)
    check('real_lk_1080p_legacy_fields_exact', old_r_lk == legacy_fields(new_r_lk),
          method=new_r_lk['registration_method'])
    check('real_lk_synthetic_translation_accepted', new_r_lk['registration_method'] == 'lk')
    check('lk_reference_identity_converted_once',
          new_lk.one(0, reference)['coordinate_contract']['identity_compatibility'])

    # A failed LK attempt must use the correctly converted original SIFT path.
    failing = new_stream.LKRegistrationKernel(updated, reference)
    failing.track = lambda *args: (None, None, None)
    fallback = failing.one(1, current)
    check('forced_lk_failure_sift_fallback', fallback['registration_method'] == 'sift_fallback'
          and fallback['H_source_to_reference'] == new_r['H_source_to_reference'])

    for width, height in [(1280, 720), (3840, 2160), (1000, 1000), (1280, 800)]:
        c = Coordinates(width, height)
        native_table = table * [width/1920, height/1080]
        k = new_stream.RegistrationKernel(reference, 0, native_table, cfg, (width, height))
        # Decimal roundoff near integer mask boundaries is avoided by these
        # exactly representable table corners for all listed scales.
        check(f'mask_same_reference_grid_{width}x{height}', np.array_equal(k.mask, updated.mask))
        r = k.one(1, current)
        expected = c.native_matrix(new_r['H_source_to_reference'])
        check(f'real_sift_native_matrix_{width}x{height}', r['status'] == 'accepted' and
              np.allclose(r['H_source_to_reference'], expected, atol=1e-10, rtol=1e-10))
        native_lk = new_stream.LKRegistrationKernel(k, reference).one(1, current)
        expected_lk = c.native_matrix(new_r_lk['H_source_to_reference'])
        check(f'real_lk_native_matrix_{width}x{height}', native_lk['registration_method'] == 'lk'
              and np.allclose(native_lk['H_source_to_reference'], expected_lk, atol=1e-10, rtol=1e-10))
        canonical_residual = new_r['stats']['holdout_p75_px']
        check(f'native_residual_bound_{width}x{height}',
              np.isclose(r['stats']['holdout_p75_px'], canonical_residual*c.residual_bound_scale))
        # Rotations become general affine maps under anisotropic native scaling.
        angle = .07
        h = np.array([[np.cos(angle), -np.sin(angle), 12.],
                      [np.sin(angle), np.cos(angle), -8.], [0., 0., 1.]])
        points = np.c_[np.array([[200., 300.], [550., 200.]]), np.ones(2)]
        native = points @ c.inverse.T
        actual = native @ c.native_matrix(h).T
        expected_points = (points @ h.T) @ c.inverse.T
        check(f'rotation_translation_conjugation_{width}x{height}', np.allclose(actual, expected_points))
        # Operator norm upper-bounds every residual direction, including
        # anisotropic dimensions; use random vectors, not just one axis.
        residual = rng.normal(size=(100, 2))
        check(f'nonisotropic_uncertainty_is_conservative_{width}x{height}', np.all(
            np.linalg.norm(residual * np.diag(c.inverse)[:2], axis=1) <=
            c.residual_bound_scale*np.linalg.norm(residual, axis=1)+1e-12))

    gray = [reference, current]
    old_batch = old_engine.register_frames(gray, 0, table, cfg, 1)
    new_batch = new_engine.register_frames(gray, 0, table, cfg, 1)
    check('nonstreaming_1080p_exact', old_batch == [legacy_fields(r) for r in new_batch])
    native_batch = new_engine.register_frames(gray, 0, table*2/3, cfg, 1, native_size=(1280,720))
    check('nonstreaming_720p_native_matrix', np.allclose(native_batch[1]['H_source_to_reference'],
          Coordinates(1280,720).native_matrix(new_batch[1]['H_source_to_reference'])))
    stream = new_stream.RegistrationStream(gray, 0, table*2/3, cfg, 1, (1280,720))
    stream.offer([0, 1])
    rows, metrics = stream.finish()
    check('streaming_720p_propagates_dimensions_and_joins',
          all(r['coordinate_contract']['native_size'] == [1280,720] for r in rows)
          and metrics['worker_threads_joined'] and stream.closed)
    blank = np.zeros_like(reference)
    empty = new_stream.RegistrationKernel(blank, 0, table*2/3, cfg, (1280,720)).one(1, blank)
    check('featureless_registration_unknown', empty['status'] == 'unknown' and
          empty['coordinate_contract']['matrix_space'] == 'native_pixels')

    # Frozen head code is byte-identical and sees the same feature schema.
    for name in ['contact_pair_v001', 'ds_unified_v001']:
        for p in (old/name).glob('*.py'):
            check(f'frozen_source_{name}_{p.name}', p.read_bytes() == (new/name/p.name).read_bytes())
    old_features = importlib.import_module('g1_old.contact_pair_v001.features')
    new_features = importlib.import_module('g1_new.contact_pair_v001.features')
    d = dict(raw_detections=[dict(observed_frame_id=i, center_is_padding=False,
             detection=dict(x=300.+i, y=400.+(-1)**i, conf=.9)) for i in range(7)],
             e06=dict(prior=dict(usable=False)), e03=dict(centers=[],candidates=[]),
             baseline_events=[], automatic_z=dict(windows=[],candidates=[],current_2d=[],events=[],fused=[]),
             z_joint_v001=dict(final_output=[]), z_plane_v001=dict(final_output=[]),
             z_gap_v001=dict(final_output=[]))
    check('head_feature_schema_30_unchanged', len(new_features.NAMES) == 30 and
          new_features.NAMES == old_features.NAMES)
    check('same_input_head_features_exact', np.array_equal(
        old_features.make_features(copy.deepcopy(d), 8), new_features.make_features(copy.deepcopy(d), 8)))

    # Prepared registrations are an interface, not a way to reuse old 720p
    # canonical matrices as if they were already native.
    class EmptyZ:
        def predict(self, windows, *args):
            assert windows == []
            return []
    engine = new_engine.Engine(None, EmptyZ(), 1)
    chosen = dict(frame_id=0, keypoints_xy=(table*2/3).tolist(), visibility=[1]*13,
                  geometry=dict(usable=True))
    prepared = dict(review=[chosen], chosen=chosen, registration=copy.deepcopy(native_batch),
                    table_reference_sec=0., stream_metrics=dict(registration_lifetime_sec=0.))
    meta = SimpleNamespace(width=1280,height=720,n_frames=2)
    raw = [dict(observed_frame_id=1,center_is_padding=False,detection=dict(x=500.,y=400.,conf=.9))]
    events, diag = engine.evaluate(gray,{},raw,meta,np.arange(2)/24.96,prepared)
    check('engine_prepared_native_contract_and_sparse_fallback', not events and
          diag['windows'][0]['status'] == 'unknown_observation_support')
    for kind in ('legacy', 'wrong_dimensions'):
        invalid = copy.deepcopy(prepared)
        if kind == 'legacy':
            for r in invalid['registration']:
                r.pop('coordinate_contract')
        else:
            invalid['registration'][0]['coordinate_contract']['native_size'] = [1920,1080]
        try:
            engine.evaluate(gray,{},raw,meta,np.arange(2)/24.96,invalid)
        except ValueError as exc:
            check('prepared_rejects_'+kind, 'coordinate contract mismatch' in str(exc))
        else:
            raise AssertionError(kind)
    unknown, diag = engine.evaluate(gray,{},raw,meta,None,prepared)
    check('unknown_clock_neutral_3d_fallback', not unknown and diag['status'] == 'unknown_video_timestamps')
    try:
        Coordinates(1280,720).native_record(native_batch[0])
    except ValueError:
        check('double_conversion_rejected', True)
    else:
        raise AssertionError('Double conversion accepted')

    # All downstream geometric filters consume the converted native residual.
    plane = importlib.import_module('g1_new.z_plane_v001.evidence_filter')
    evidence = []
    for scale, r in [(1., new_r), (2/3, native_batch[1])]:
        context = dict(z_events=set(), chosen=dict(keypoints_xy=(table*scale).tolist(),
                       geometry=dict(limit_px=10*scale)), windows={},
                       raw={f:dict(x=1800*scale,y=950*scale,conf=.9) for f in (0,1,2)},
                       registration={f:r for f in (0,1,2)})
        evidence.append(plane.evidence(dict(frame_id=1,x=1800*scale,y=950*scale),context))
    check('plane_evidence_native_units_scale_equivalently', all(e['reject_plane'] for e in evidence) and
          np.isclose(evidence[1]['plane_observations'][1]['margin_px'],
                     evidence[0]['plane_observations'][1]['margin_px']*2/3))

    result = dict(status='passed', scope='synthetic images/observations; real CPU SIFT and LK; no video/GT/model forward',
                  check_count=len(checks), checks=checks,
                  sift_native720_matrix=native_batch[1]['H_source_to_reference'],
                  performance_claim=False, spatial_accuracy_claim=False)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_bytes((json.dumps(result, indent=2, ensure_ascii=False)+'\n').encode('utf8'))
    print(json.dumps(dict(status='passed', checks=len(checks), output=str(a.output))))


if __name__ == '__main__':
    main()
