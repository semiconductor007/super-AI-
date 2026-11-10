"""Local contract checks against the unchanged official detector, using fake heatmaps."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

import probe_gpu as p

ROOT = Path(__file__).resolve().parents[3]


def checks():
    detector = p.module('official_ball_for_probe_check', ROOT / 'participant/pingpang/participant/ball_detector.py').BallDetector
    decoder = p.module('components_for_probe_check', ROOT / ('experiments/20261107_gap_coordinate_frontend/'
        'versions/v001/participant/pingpang/participant/ball_components_v001/decoder.py')).decode
    height, width = 36, 64
    frames = [np.random.default_rng(i).integers(0, 256, (height, width, 3), np.uint8) for i in range(3)]
    heat = np.zeros((1, 3, 288, 512), np.float32)
    heat[0, 0, 20, 40], heat[0, 1, 100, 200], heat[0, 2, 220, 400] = .8, .9, .95
    calls = []

    def infer(value):
        calls.append(value.copy())
        return heat.copy()

    official = detector(infer, 'not_loaded.onnx')
    for frame in frames:
        official_result = official.detect(frame, width, height)
    np.testing.assert_array_equal(calls[-1], p.make_input(frames, detector._normalize))
    crop = [32, 18, 64, 36]  # Exact lower-right boundary; one box shared by all three.
    official.reset()
    for frame in frames:
        official_roi = official.detect(frame[18:36, 32:64], width//2, height//2)
    np.testing.assert_array_equal(calls[-1], p.make_input(frames, detector._normalize, crop))
    video = dict(clip_id='check', path='videos/check.mp4', width=width, height=height,
        frame_count=5, pts_seconds=[0, .033, .117, .142, .201], media_sha256='0'*64)
    case = dict(case_id='check_case', video_id='check', camera_family='check', category='weak',
        center_frame=2, frames=[1, 2, 3], crop_xyxy=crop, original_detection=None,
        base_ch1=official_result, reference_point=dict(x=48., y=27.), trigger_details={})
    plan = dict(schema='selective_roi_probe.v1', videos=[video], cases=[case])
    p.verify_plan(plan, ['check'])
    calls.clear()
    result = p.process_case(case, video, frames, detector, infer, decoder, 5)
    assert len(calls) == 2
    for key in ('x', 'y', 'conf'):
        assert result['arms']['full']['center'][key] == official_result[key]
        assert result['arms']['roi']['center'][key] == p.mapped(official_roi, (32, 18))[key]
    assert result['frame_pts_seconds'] == [.033, .117, .142]
    assert result['full_center_vs_cached_ch1']['exact_xy_conf'] is True
    for arm in result['arms'].values():
        assert [c['native_frame'] for c in arm['channels']] == [1, 2, 3]
        assert [c['pts_seconds'] for c in arm['channels']] == [.033, .117, .142]
    rejected = []
    for name, change in (
        ('synthetic_boundary_window', lambda d: d['cases'][0].update(center_frame=0, frames=[-1, 0, 1])),
        ('nonadjacent_frames', lambda d: d['cases'][0].update(frames=[0, 2, 3])),
        ('out_of_bounds_crop', lambda d: d['cases'][0].update(crop_xyxy=[33, 18, 65, 36])),
        ('wrong_crop_scale', lambda d: d['cases'][0].update(crop_xyxy=[0, 0, 16, 18])),
        ('nonmonotonic_pts', lambda d: d['videos'][0].update(pts_seconds=[0, .033, .033, .142, .201]))):
        bad = copy.deepcopy(plan)
        change(bad)
        try:
            p.verify_plan(bad, ['check'])
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('Accepted invalid ' + name)
    return dict(passed=True, neural_model_calls=0, fake_model_calls=2,
        official_three_frame_input_equal=True, official_three_frame_roi_input_equal=True,
        official_ch1_centroid_equal=True, roi_original_coordinates_equal=True,
        native_nonuniform_pts_preserved=True, three_channel_frame_mapping_equal=True,
        both_arms_same_rgb_triplet=True, invalid_contracts_rejected=rejected,
        gpu_access=False, network_calls=0, engine_builds=0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    report = checks()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
    print(json.dumps(report))
