"""Frozen adjacent-three-frame full/ROI probe; never trains or builds an engine.

Only selected windows receive model calls. The surrounding batch owns GPU and
official preflight checks. --verify-only reads hashes/metadata without TRT imports.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import time
import traceback


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def contained(root, relative):
    name = PurePosixPath(relative)
    require(not name.is_absolute() and '..' not in name.parts and ':' not in relative
            and '\\' not in relative and str(name) == relative, 'Unsafe relative path')
    target, root = (Path(root) / relative).resolve(), Path(root).resolve()
    require(target.is_relative_to(root), 'Path escaped input root')
    return target


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def verify_plan(plan, allowed):
    require(plan['schema'] == 'selective_roi_probe.v1', 'Wrong plan schema')
    videos, cases = plan['videos'], plan['cases']
    require(0 < len(cases) <= 90, 'Expected 1-90 frozen windows')
    by_id = {v['clip_id']: v for v in videos}
    require(len(by_id) == len(videos) and set(by_id) <= set(allowed), 'Development-only video scope differs')
    require(len({c['case_id'] for c in cases}) == len(cases), 'Duplicate case id')
    require(len({(c['video_id'], c['center_frame']) for c in cases}) == len(cases), 'Duplicate window')
    require({c['video_id'] for c in cases} == set(by_id), 'Unused or missing video')
    for video in videos:
        n, w, h = (video[k] for k in ('frame_count', 'width', 'height'))
        pts = video['pts_seconds']
        require(all(type(x) is int and x > 0 for x in (n, w, h)) and w >= 2 and h >= 2,
                'Invalid video dimensions/count')
        require(len(pts) == n and all(math.isfinite(p) for p in pts)
                and all(a < b for a, b in zip(pts, pts[1:])), 'Invalid native PTS')
        contained(Path.cwd(), video['path'])
        require(len(video['media_sha256']) == 64, 'Missing media identity')
    for case in cases:
        video = by_id[case['video_id']]
        t, frames = case['center_frame'], case['frames']
        require(type(t) is int and 0 < t <= video['frame_count'] - 3
                and frames == [t-1, t, t+1] and all(type(i) is int for i in frames),
                'Input must contain three real adjacent native frames')
        crop = case['crop_xyxy']
        require(len(crop) == 4 and all(type(x) is int for x in crop), 'Integer crop required')
        x0, y0, x1, y1 = crop
        require(0 <= x0 < x1 <= video['width'] and 0 <= y0 < y1 <= video['height']
                and x1-x0 == video['width']//2 and y1-y0 == video['height']//2,
                'Crop must be one shared in-bounds half-width/half-height rectangle')
        require(case['category'] in ('weak', 'suspect', 'control'), 'Unexpected category')
        for key in ('base_ch1', 'original_detection', 'reference_point', 'trigger_details', 'camera_family'):
            require(key in case, 'Missing case provenance: ' + key)
    return by_id


def verify(plan_path, contract_path, project=None, input_root=None, local=False):
    plan, contract = read(plan_path), read(contract_path)
    require(contract['schema'] == 'selective_roi_runtime.v1'
            and sha(plan_path) == contract['plan_sha256'], 'Runtime contract/plan identity differs')
    require(contract['heat_threshold'] == 0.7 and contract['reliable_peak'] == 0.75
            and contract['input_shape'] == [1, 9, 288, 512]
            and contract['max_components'] == 5 and contract['warmup_calls'] == 1,
            'Fixed probe configuration changed')
    require(len(set(contract['development_video_ids'])) == 121, 'Development allowlist differs')
    by_id = verify_plan(plan, contract['development_video_ids'])
    runtime = Path(project or contract['server_project'])
    for relative, digest in contract['official_runtime_sha256'].items():
        require(sha(contained(runtime, relative)) == digest, 'Official runtime differs: ' + relative)
    require(sha(Path(__file__).with_name('probe_component_decoder.py')) == contract['component_decoder_sha256'],
            'Frozen component decoder differs')
    if not local:
        for name in ('engine', 'onnx'):
            require(sha(contract[name]['server_path']) == contract[name]['sha256'], 'Model identity differs: ' + name)
    for video in plan['videos']:
        path = Path(video['local_path']) if local and input_root is None else contained(
            input_root or contract['server_input_root'], video['path'])
        require(sha(path) == video['media_sha256'], 'Media differs: ' + video['clip_id'])
    return plan, contract, by_id


def make_input(frames, normalize, crop=None):
    """Use the official normalization, with the exact same crop for all frames."""
    import numpy as np
    require(len(frames) == 3 and len({f.shape for f in frames}) == 1, 'Three same-size RGB frames required')
    for frame in frames:
        require(frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3, 'Expected uint8 RGB')
    if crop is not None:
        x0, y0, x1, y1 = crop
        frames = [frame[y0:y1, x0:x1] for frame in frames]
    value = np.concatenate([normalize(frame) for frame in frames], axis=0)[None]
    require(value.shape == (1, 9, 288, 512) and value.dtype == np.float32
            and value.flags.c_contiguous and np.isfinite(value).all(), 'Invalid model input')
    return value


def mapped(point, offset):
    return None if point is None else dict(point, x=point['x']+offset[0], y=point['y']+offset[1])


def decode_channels(heat, decode, width, height, offset, frames, pts, max_components):
    import numpy as np
    require(heat.shape == (1, 3, 288, 512) and np.isfinite(heat).all(), 'Unexpected model heatmaps')
    rows = []
    for channel, frame in enumerate(frames):
        decoded = decode(heat[0, channel], width, height)
        parts = sorted(decoded['components'], key=lambda p: (-p['mass'], p['component_id']))
        point = mapped(decoded['all_pixel'], offset)
        rows.append(dict(channel=channel, native_frame=frame, pts_seconds=pts[frame],
            all_pixel=point, reliable=point is not None and point['conf'] >= 0.75,
            heatmap_peak=float(heat[0, channel].max()), component_count=len(parts),
            components=[mapped(p, offset) for p in parts[:max_components]],
            components_truncated=len(parts) > max_components,
            largest_mass=mapped(decoded['largest_mass'], offset)))
    return rows


def compare_points(current, previous):
    result = dict(current_present=current is not None, previous_present=previous is not None)
    if current is not None and previous is not None:
        dx, dy = current['x']-previous['x'], current['y']-previous['y']
        result.update(dx=dx, dy=dy, distance_px=math.hypot(dx, dy),
                      conf_difference=current['conf']-previous['conf'],
                      exact_xy_conf=all(current[k] == previous[k] for k in ('x', 'y', 'conf')))
    return result


def process_case(case, video, frames, detector, infer, decode, max_components):
    x0, y0, x1, y1 = case['crop_xyxy']
    arms = {}
    for name, crop, width, height, offset in (
        ('full', None, video['width'], video['height'], (0, 0)),
        ('roi', case['crop_xyxy'], x1-x0, y1-y0, (x0, y0))):
        tick = time.perf_counter()
        value = make_input(frames, detector._normalize, crop)
        prep = time.perf_counter()-tick
        tick = time.perf_counter()
        heat = infer(value)
        elapsed = time.perf_counter()-tick
        tick = time.perf_counter()
        channels = decode_channels(heat, decode, width, height, offset, case['frames'],
                                   video['pts_seconds'], max_components)
        arms[name] = dict(center=channels[1]['all_pixel'], reliable=channels[1]['reliable'], channels=channels,
            input_shape=list(value.shape), input_sha256=hashlib.sha256(value.tobytes()).hexdigest(),
            seconds=dict(prepare=prep, infer=elapsed, diagnostic_decode=time.perf_counter()-tick),
            model_calls=1)
    return dict(case_id=case['case_id'], video_id=case['video_id'], category=case['category'],
        camera_family=case['camera_family'], center_frame=case['center_frame'], frames=case['frames'],
        frame_pts_seconds=[video['pts_seconds'][i] for i in case['frames']], crop_xyxy=case['crop_xyxy'],
        reference_point=case['reference_point'], original_detection=case['original_detection'],
        base_ch1=case['base_ch1'], trigger_details=case['trigger_details'], arms=arms,
        full_center_vs_cached_ch1=compare_points(arms['full']['center'], case['base_ch1']),
        roi_center_vs_full=compare_points(arms['roi']['center'], arms['full']['center']),
        rgb_source='PyAV sequential native decode; frame.to_ndarray(format=rgb24); shared raw frames',
        raw_rgb_sha256=[hashlib.sha256(f.tobytes()).hexdigest() for f in frames])


def run(plan, contract, project, input_root, output):
    import av
    import cv2
    import numpy as np
    import torch
    sys.path.insert(0, str(project))
    from core.trt import TrtModel
    detector = module('frozen_official_ball_detector', project / 'participant/ball_detector.py').BallDetector
    decode = module('fixed_component_decoder', Path(__file__).with_name('probe_component_decoder.py')).decode
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    tick = time.perf_counter()
    model = TrtModel(contract['engine']['server_path'])
    require(model.input_shape == (1, 9, 288, 512) and model.output_shape == (1, 3, 288, 512),
            'Engine input/output shape changed')
    model_load_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    warm = make_input([np.zeros((288, 512, 3), np.uint8)]*3, detector._normalize)
    model.infer(warm)
    warmup_seconds = time.perf_counter()-tick
    save(output / 'execution_plan.json', dict(plan_sha256=contract['plan_sha256'], argv=sys.argv,
        engine=contract['engine'], onnx=contract['onnx'], official_runtime_sha256=contract['official_runtime_sha256'],
        model_loading='core.trt.TrtModel existing engine directly; no builder or fallback',
        model_load_seconds=model_load_seconds, warmup_calls=1, warmup_seconds=warmup_seconds,
        labels_read=False, event_scoring_runs=0, training_runs=0, actual_order=['full', 'roi']))
    reports, model_calls = [], 0
    with (output / 'probe_results.jsonl').open('x', encoding='utf-8') as stream_out:
        for video in plan['videos']:
            cases = sorted((c for c in plan['cases'] if c['video_id'] == video['clip_id']),
                           key=lambda c: c['center_frame'])
            by_end = {c['center_frame']+1: c for c in cases}
            needed = {i for c in cases for i in c['frames']}
            recent = deque(maxlen=3)
            seconds = Counter()
            count = emitted = rgb_count = 0
            video_tick = time.perf_counter()
            with av.open(str(contained(input_root, video['path']))) as container:
                iterator = iter(container.decode(container.streams.video[0]))
                while True:
                    tick = time.perf_counter()
                    try:
                        frame = next(iterator)
                    except StopIteration:
                        seconds['decode'] += time.perf_counter()-tick
                        break
                    seconds['decode'] += time.perf_counter()-tick
                    require(count < video['frame_count'] and frame.pts is not None and frame.time_base is not None,
                            'Native frame/PTS unavailable')
                    actual_pts = float(frame.pts*frame.time_base)
                    require(abs(actual_pts-video['pts_seconds'][count]) <= 1e-8
                            and (frame.width, frame.height) == (video['width'], video['height']),
                            'Native PTS or dimensions changed: ' + video['clip_id'])
                    if count in needed:
                        tick = time.perf_counter()
                        rgb = frame.to_ndarray(format='rgb24')
                        seconds['rgb_conversion'] += time.perf_counter()-tick
                        recent.append((count, rgb))
                        rgb_count += 1
                    if count in by_end:
                        case = by_end[count]
                        require([i for i, _ in recent] == case['frames'], 'Window pixels do not match frame indices')
                        result = process_case(case, video, [f for _, f in recent], detector,
                                              model.infer, decode, contract['max_components'])
                        result['plan_sha256'] = contract['plan_sha256']
                        for name, arm in result['arms'].items():
                            for key, value in arm['seconds'].items():
                                seconds[name + '_' + key] += value
                        stream_out.write(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n')
                        stream_out.flush()
                        model_calls += 2
                        emitted += 1
                    count += 1
            require(count == video['frame_count'] and emitted == len(cases), 'Incomplete video/cases')
            report = dict(video_id=video['clip_id'], native_frames_decoded=count, rgb_frames_converted=rgb_count,
                selected_cases=emitted, model_calls=2*emitted, native_pts_verified=True,
                media_sha256=video['media_sha256'], seconds=dict(seconds), wall_seconds=time.perf_counter()-video_tick)
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    require(model_calls == 2*len(plan['cases']), 'Unexpected model call count')
    save(output / 'summary.json', dict(schema='selective_roi_probe_result.v1', videos=len(reports),
        cases=len(plan['cases']), selected_window_model_calls=model_calls, warmup_model_calls=1,
        model_load_seconds=model_load_seconds, warmup_seconds=warmup_seconds,
        probe_wall_seconds=time.perf_counter()-started, per_video=reports,
        engine=contract['engine'], onnx=contract['onnx'], plan_sha256=contract['plan_sha256'],
        result_sha256=sha(output / 'probe_results.jsonl'), labels_read=False, training_runs=0,
        event_scoring_runs=0, images_saved=0, full_inference_fps=None,
        limitations=['Selected-window paired diagnostic, not whole-chain FPS or event accuracy.',
            'Cached ch1 differences are reported and must be diagnosed before attributing changes to ROI.',
            'A reliable peak or additional point does not establish correct ball localization.',
            'The crop changes spatial context while retaining the three real native timestamps.']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--runtime-contract', type=Path, required=True)
    ap.add_argument('--project', type=Path)
    ap.add_argument('--input-root', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--local', action='store_true')
    args = ap.parse_args()
    require(not args.local or args.verify_only, 'Local mode only verifies files; no neural inference')
    require(args.verify_only or (sys.platform == 'linux' and args.output is not None),
            'Execution requires Linux GPU server and a new output directory')
    started = datetime.now(timezone.utc).isoformat()
    tick = time.perf_counter()
    if args.output is not None:
        require(not args.verify_only, 'Read-only verification does not accept an output directory')
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        plan, contract, _ = verify(args.plan, args.runtime_contract, args.project, args.input_root, args.local)
        verify_seconds = time.perf_counter()-tick
        if args.verify_only:
            print(json.dumps(dict(verified=True, cases=len(plan['cases']), videos=len(plan['videos']),
                                  neural_model_calls=0, tensorrt_imported=False, local=args.local)))
            return
        run(plan, contract, Path(args.project or contract['server_project']).resolve(),
            Path(args.input_root or contract['server_input_root']), args.output)
    except BaseException:
        if args.output is not None:
            save(args.output / 'run_status.json', dict(status='failed', exit_code=1, pid=os.getpid(),
                started_at=started, finished_at=datetime.now(timezone.utc).isoformat(), traceback=traceback.format_exc()))
            (args.output / 'exit_code.txt').write_text('1\n', encoding='ascii')
        raise
    save(args.output / 'run_status.json', dict(status='completed', exit_code=0, pid=os.getpid(),
        started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
        verification_seconds=verify_seconds, end_wall_seconds=time.perf_counter()-tick))
    (args.output / 'exit_code.txt').write_text('0\n', encoding='ascii')


if __name__ == '__main__':
    main()
