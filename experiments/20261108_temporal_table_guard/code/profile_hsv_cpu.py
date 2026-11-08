"""Two fixed 12-frame CPU microprofiles; no model, labels, or event scoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
BUNDLE = EXP / 'runs/packet_v001/bundle'
SOURCE = EXP / 'versions/v001/participant/pingpang/participant/table_guard_temporal_v001/sampling.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fast_score(before, after):
    if before is None:
        return 0.0
    sums = np.asarray(cv2.sumElems(cv2.absdiff(after, before))[:3], dtype=np.float64)
    return float((sums / (after.shape[0] * after.shape[1])).mean())


def measure(operation, repeats, items):
    operation()
    values = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        values.append(time.perf_counter() - started)
    return dict(repeats=repeats, items_per_repeat=items,
                median_seconds=statistics.median(values),
                minimum_seconds=min(values), maximum_seconds=max(values),
                median_ms_per_item=1000 * statistics.median(values) / items,
                raw_seconds=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=21)
    parser.add_argument('--output', type=Path, default=EXP / 'analysis/hsv_profile_v001.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    spec = importlib.util.spec_from_file_location('frozen_temporal_sampling', SOURCE)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    report = dict(schema='local_hsv_cpu_microprofile.v1',
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Local CPU, first 12 frames of first public and first long manifest videos only; not server timing or complete inference FPS.',
                  environment=dict(python=sys.version, executable=sys.executable,
                                   platform=platform.platform(), opencv=cv2.__version__,
                                   numpy=np.__version__, opencv_threads=cv2.getNumThreads(),
                                   opencv_optimized=cv2.useOptimized()),
                  frozen_sampling_sha256=sha(SOURCE), script_sha256=sha(Path(__file__)),
                  training_runs=0, model_forwards=0, scoring_runs=0,
                  protected33_used=False, input_labels_used=False, frozen_code_changed=False,
                  protocol='Exactly 12 initial decoded RGB frames; 12 signatures and 11 adjacent differences. One warmup and 21 repeats per timing by default. Same decoded arrays reused, decoding excluded. No thread settings changed.',
                  videos=[])
    started_all = time.perf_counter()
    for dirname in ('input', 'input_long'):
        manifest = BUNDLE / dirname / 'manifest.json'
        entry = json.loads(manifest.read_text(encoding='utf-8-sig'))['videos'][0]
        video = manifest.parent / entry['path']
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError('Cannot open fixed video: ' + str(video))
        frames = []
        try:
            for _ in range(12):
                success, bgr = capture.read()
                if not success:
                    raise RuntimeError('Fewer than 12 decoded frames')
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
        height = max(1, round(frames[0].shape[0] * frozen.HSV_WIDTH / frames[0].shape[1]))
        small = [cv2.resize(f, (frozen.HSV_WIDTH, height), interpolation=cv2.INTER_AREA) for f in frames]
        hsv = [cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in small]
        signature_equal = all(np.array_equal(h, frozen.hsv_signature(f)) for h, f in zip(hsv, frames))
        pairs = list(zip(hsv[:-1], hsv[1:]))
        old_scores = [frozen.content_score(a, b) for a, b in pairs]
        new_scores = [fast_score(a, b) for a, b in pairs]
        exact_difference = all(np.array_equal(np.abs(b.astype(np.int16) - a.astype(np.int16)),
                                               cv2.absdiff(b, a)) for a, b in pairs)
        sums_equal = all(np.array_equal(np.abs(b.astype(np.int16) - a.astype(np.int16)).sum(axis=(0, 1), dtype=np.int64),
                                       np.asarray(cv2.sumElems(cv2.absdiff(b, a))[:3])) for a, b in pairs)
        scores_exact = [x.hex() for x in old_scores] == [x.hex() for x in new_scores]
        assert signature_equal and exact_difference and sums_equal and scores_exact
        assert frozen.content_score(None, hsv[0]) == fast_score(None, hsv[0])
        operations = {
            'resize_inter_area': (lambda: [cv2.resize(f, (frozen.HSV_WIDTH, height), interpolation=cv2.INTER_AREA) for f in frames], 12),
            'rgb_to_hsv': (lambda: [cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in small], 12),
            'original_content_score': (lambda: [frozen.content_score(a, b) for a, b in pairs], 11),
            'absdiff_sum_content_score': (lambda: [fast_score(a, b) for a, b in pairs], 11),
        }
        timings = {name: measure(fn, args.repeats, count) for name, (fn, count) in operations.items()}
        original = timings['original_content_score']['median_seconds']
        optimized = timings['absdiff_sum_content_score']['median_seconds']
        original_three = original + timings['resize_inter_area']['median_seconds'] + timings['rgb_to_hsv']['median_seconds']
        report['videos'].append(dict(dataset=dirname, video_id=entry['video_id'],
            video_path=str(video), video_sha256=sha(video), manifest_sha256=sha(manifest),
            frame_ids=list(range(12)), rgb_shape=list(frames[0].shape), hsv_shape=list(hsv[0].shape),
            first_frame_rgb_sha256=hashlib.sha256(frames[0].tobytes()).hexdigest(),
            exact_checks=dict(original_hsv_generation=signature_equal, integer_difference=exact_difference,
                              channel_sums=sums_equal, score_float_hex=scores_exact,
                              first_frame_zero=True,
                              cut_decisions=[x >= frozen.CUT_THRESHOLD for x in old_scores] == [x >= frozen.CUT_THRESHOLD for x in new_scores]),
            original_scores=old_scores, candidate_scores=new_scores,
            original_score_float_hex=[x.hex() for x in old_scores], timings=timings,
            diagnostic=dict(content_score_speed_ratio=original / optimized,
                            resize_fraction_of_three_component_medians=timings['resize_inter_area']['median_seconds'] / original_three,
                            original_score_fraction_of_three_component_medians=original / original_three,
                            component_median_saved_seconds=original - optimized,
                            saved_fraction_of_three_component_medians=(original - optimized) / original_three)))
    report.update(completed=True, elapsed_seconds=time.perf_counter() - started_all,
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  limitations=['Only two initial snippets and 22 adjacent pairs; no cuts observed is not transition coverage.',
                               'Microtiming uses warm repeated arrays on this Windows CPU; components may interact during real inference.',
                               'Exact equality is verified for these samples only; no server speed or complete-output equivalence claim.',
                               'Full-size INTER_AREA and RGB-to-HSV are unchanged; speed gained in content_score cannot remove their cost.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(completed=True, output=str(args.output), elapsed_seconds=report['elapsed_seconds'],
        videos=[dict(video_id=x['video_id'], exact_checks=x['exact_checks'], diagnostic=x['diagnostic'],
                     median_ms={k:v['median_ms_per_item'] for k,v in x['timings'].items()}) for x in report['videos']]), ensure_ascii=True))


if __name__ == '__main__':
    main()
