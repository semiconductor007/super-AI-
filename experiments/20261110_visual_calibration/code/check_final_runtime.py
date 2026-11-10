"""Synthetic inference checks only: no optimizer, fitted checkpoint or video decode."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch


EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
NEW = EXP / 'versions/v001/participant/pingpang/participant/visual_calibration_v001'
OLD = EXPERIMENTS / ('20261109_deadline_visual_release/versions/v001/participant/pingpang/'
                     'participant/channel_visual_shortlist_v001')
BASE = EXPERIMENTS / '20261109_deadline_visual_release/runs/visual_stage_v001/participant/pingpang'
TRAIN_MODEL = EXPERIMENTS / ('20261110_adapted_visual_contact/versions/v001/participant/'
                            'pingpang/participant/adapted_visual_v001/model.py')
EXTRACTOR = EXPERIMENTS / '20261110_adapted_visual_contact/code/extract_stem_features.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def function_only(path, name, globals_):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    selected = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    isolated = ast.Module(body=[selected], type_ignores=[])
    exec(compile(isolated, str(path), 'exec'), globals_)
    return globals_[name]


def identity(events):
    return [tuple(e[k] for k in ('candidate_id', 'frame_id', 'pts_seconds', 'x', 'y')) for e in events]


def lifecycle_check():
    """Exercise the real wrapper methods with a harmless parent/metadata stub."""
    class Parent:
        def reset(self, meta):
            self.parent_reset = True

        def process_frame(self, frame, meta):
            if getattr(self, 'frame_failure', False):
                raise ValueError('synthetic frame failure')
            return ['parent_frame']

        def finish_video(self, meta):
            if getattr(self, 'finish_failure', False):
                raise ValueError('synthetic finish failure')
            return ['parent_final']

    tree = ast.parse((NEW / 'solution.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Solution')
    assert [base.id for base in cls.bases] == ['ChannelTable']
    namespace = dict(ChannelTable=Parent, FRAME_MEMORY_LIMIT=1536*1024*1024)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(NEW/'solution.py'), 'exec'), namespace)
    solution = namespace['Solution']()
    solution.visual_frames = []
    small = np.zeros((2, 2, 3), np.uint8)
    allowed = SimpleNamespace(width=1024, height=1024, n_frames=512)
    too_long = SimpleNamespace(width=1024, height=1024, n_frames=513)
    solution.reset(allowed)
    assert solution.retain_visual_frames and solution.parent_reset
    assert solution.process_frame(small, None) == ['parent_frame']
    assert solution.visual_frames[0] is small
    assert solution.finish_video(allowed) == ['parent_final'] and not solution.visual_frames
    solution.reset(too_long)
    assert not solution.retain_visual_frames
    solution.process_frame(small, None)
    assert not solution.visual_frames
    solution.reset(allowed)
    solution.visual_frames.append(small)
    solution.frame_failure = True
    try:
        solution.process_frame(small, None)
    except ValueError:
        pass
    else:
        raise AssertionError('Frame failure was swallowed')
    assert not solution.visual_frames
    solution.frame_failure = False
    solution.visual_frames.append(small)
    solution.finish_failure = True
    try:
        solution.finish_video(allowed)
    except ValueError:
        pass
    else:
        raise AssertionError('Finish failure was swallowed')
    assert not solution.visual_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261110)
    rng = np.random.default_rng(20261110)
    assert sha(NEW/'model.py') == sha(TRAIN_MODEL)
    assert sha(NEW/'shortlist.py') == sha(OLD/'shortlist.py')
    sys.path.insert(0, str(BASE))
    import participant
    participant.__path__.append(str(NEW.parent))
    from participant.visual_calibration_v001 import rgb
    from participant.visual_calibration_v001.model import ContactVisualModel
    from participant.visual_calibration_v001.runtime import Runtime, score_candidates
    from participant.visual_calibration_v001.calibration import calibrate, fuse
    from participant.visual_calibration_v001.shortlist import shortlist_ids
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events

    old_rgb = module('reference_visual_rgb', OLD/'rgb.py')
    reference_crop = function_only(EXTRACTOR, 'crop_rgb96', dict(np=np, Image=Image))
    crop_checks = 0
    for height, width in ((720, 1280), (360, 640), (128, 192)):
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        for x, y in ((0., 0.), (width-1., height-1.), (width*.47+.5, height*.61+.5)):
            for scale in (80, 192):
                side = max(32, round(scale*height/720))
                assert np.array_equal(rgb.crop_rgb96(frame, x, y, side), reference_crop(frame, x, y, side))
                crop_checks += 1
    pts_sets = ([0.], [0., .04, .08, .12, .16, .20], [0., .033, .085, .12, .201, .24],
                [0., .2, .4], [0., .039999999, .080000001, .12])
    time_checks = 0
    for pts in pts_sets:
        for center in range(len(pts)):
            assert rgb.frame_ids(pts, center) == old_rgb.frame_ids(pts, center)
            time_checks += 1

    pts = [0., .04, .08, .12, .16, .20, .24]
    frames = [rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for _ in pts]
    pool = [dict(candidate_id=f'synthetic:{i}', native_frame=i, native_pts_seconds=pts[i],
                 center_observation=dict(x=8.+i*71.25, y=3.+i*45.5), sources=['synthetic'])
            for i in range(len(pts))]
    pixels, times = rgb.inputs(frames, pts, pool, 360)
    old_times = old_rgb.inputs(frames, pts, pool, 360)[1]
    assert np.array_equal(times, old_times)
    assert pixels.shape == (7, 3, 2, 3, 96, 96) and pixels.dtype == np.uint8
    for row, candidate in enumerate(pool):
        for slot, fid in enumerate(old_rgb.frame_ids(pts, candidate['native_frame'])):
            if fid is None:
                assert not pixels[row, slot].any() and not times[row, slot].any()
                continue
            obs = candidate['center_observation']
            for scale, size in enumerate((80, 192)):
                side = max(32, round(size*360/720))
                assert np.array_equal(pixels[row, slot, scale], reference_crop(frames[fid], obs['x'], obs['y'], side))
    model = ContactVisualModel().requires_grad_(False).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    whole, whole_cost = score_candidates(model, 'cpu', frames, pts, pool, 360, batch_size=len(pool))
    batched, batched_cost = score_candidates(model, 'cpu', frames, pts, pool, 360, batch_size=2)
    batch_error = float(np.max(np.abs(whole-batched)))
    assert np.allclose(whole, batched, atol=1e-6, rtol=1e-6), batch_error
    assert batched_cost['batches'] == 4 and batched_cost['maximum_batch_candidates'] == 2
    with torch.inference_mode():
        stem = model.extract_stem(torch.from_numpy(pixels))
        missing = times[:, :, 1] == 0
        stem[torch.from_numpy(missing)] = 0
        via_cache = torch.softmax(model.forward_stem(stem, torch.from_numpy(times)), -1).numpy()
    assert np.allclose(whole, via_cache, atol=1e-6, rtol=1e-6)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())

    base_probabilities = np.asarray([[.7, .1, .2], [.1, .1, .8], [.55, .3, .15],
        [.1, .75, .15], [.6, .1, .3], [.1, .2, .7], [.8, .1, .1]], np.float32)
    dense = select_events(pool, base_probabilities)
    window = [dict(dense[0], probabilities=[.9, .05, .05])]
    template = dict(candidates=pool, probabilities=base_probabilities, dense_events=dense,
        window_events=window, events=combine_events(dense, window), input_receipt={}, decision_seconds=0.)

    class Base:
        minimum_separation_seconds = .08

        def predict(self, *args):
            self.last = copy.deepcopy(template)
            return self.last

    def wrapper(a, retained):
        runtime = Runtime.__new__(Runtime)
        runtime.base, runtime.frames = Base(), retained
        runtime.device, runtime.batch_size, runtime.a, runtime.model = torch.device('cpu'), 2, a, model
        return runtime

    video = dict(pts_seconds=pts, height=360)
    zero = wrapper(0., list(frames))
    zero_result = zero.predict(video, [], [], [])
    assert identity(zero_result['events']) == identity(template['events'])
    assert np.array_equal(zero_result['probabilities'], base_probabilities)
    assert zero_result['events'] is zero.base.last['events'] and not zero.frames
    assert zero_result['input_receipt']['visual_calibration']['batches'] == 0
    missing = wrapper(.2, [])
    missing_result = missing.predict(video, [], [], [])
    assert identity(missing_result['events']) == identity(template['events'])
    assert missing_result['input_receipt']['visual_calibration']['fallback'] == 'raw_frame_memory_limit'

    keys = set(shortlist_ids(pool, base_probabilities, dense, window, .08, include_boundary=False))
    indices = [i for i, row in enumerate(pool) if row['candidate_id'] in keys]
    reference_scores = score_candidates(model, 'cpu', frames, pts, [pool[i] for i in indices], 360, batch_size=2)[0]
    expected = base_probabilities.copy()
    expected[indices] = fuse(expected[indices], calibrate(reference_scores, .2), .2, scale_aware=True)
    runtime = wrapper(.2, list(frames))
    actual = runtime.predict(video, [], [], [])
    assert np.array_equal(actual['probabilities'], expected)
    assert identity(actual['events']) == identity(combine_events(select_events(pool, expected), window))
    assert actual['window_events'] == window and not runtime.frames
    assert actual['input_receipt']['visual_calibration']['shortlisted'] == len(indices)
    lifecycle_check()
    report = dict(completed=True, training_runs=0, calibration_fits=0, video_decodes=0,
        real_checkpoint_forwards=0, random_model_only=True, device='cpu', crop_checks=crop_checks,
        native_time_checks=time_checks, synthetic_candidates=len(pool), batch_probability_max_abs_difference=batch_error,
        checks=['model_source_byte_identity', 'shortlist_source_byte_identity', 'training_crop96_exact',
                'native_frame_ids_and_masks_exact', 'constant_candidate_center', 'physical_minimum32',
                'small_batch_matches_whole_eval', 'missing_stem_slots_match_training', 'model_state_unchanged',
                'a0_original_events_and_probabilities', 'memory_fallback_original_events',
                'shortlist_from_original_CHANNEL', 'scale_aware_integration_matches_formula',
                'unchanged_window_events', 'frame_memory_boundary_and_cleanup'],
        source_sha256={name: sha(NEW/name) for name in ('solution.py', 'runtime.py', 'rgb.py', 'model.py', 'shortlist.py', 'calibration.py')},
        limitations=['No GPU runtime/FPS measurement', 'No real video evaluation',
                     'Videos beyond 1536MiB retained RGB use unchanged CHANNEL_TABLE; no second decode'])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
