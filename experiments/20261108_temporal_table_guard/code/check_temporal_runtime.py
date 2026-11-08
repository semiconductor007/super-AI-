"""Bounded local contracts and two allowed image probes; no inference or scoring."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP/'versions/v001/participant/pingpang/participant'
MOTHER = ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang/participant'
participant = ModuleType('participant')
participant.__path__ = [str(PACKAGE), str(MOTHER)]
sys.modules['participant'] = participant
sys.path.insert(0, str(ROOT/'participant/pingpang'))
from participant.table_guard_v001 import prior as old
from participant.table_guard_temporal_v001 import runtime
from participant.table_guard_temporal_v001.sampling import TemporalSampler, content_score, hsv_signature
from participant.table_guard_temporal_v001.spatial import build_spatial_prior
from participant.table_guard_temporal_v001.solution import Solution


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeDetector:
    def __init__(self, *args):
        self.calls, self.mode = 0, 'usable'
        self.info = dict(weights_sha256='synthetic')

    def predict(self, samples, width, height):
        require(len(samples) == 3, 'Old detector must receive exactly three images')
        self.calls += 1
        if self.mode == 'raise':
            raise RuntimeError('synthetic forward failure')
        observations = [dict(box=[50., 50., 150., 150.], score=.9) for _ in samples]
        if self.mode == 'missing':
            observations[0]['box'] = []
        elif self.mode == 'weak':
            observations[0]['score'] = .49
        elif self.mode == 'disagree':
            observations[0]['box'] = [200., 200., 300., 300.]
        return observations, dict(forward_calls=1, image_count=3)


def sample(pts, images=None):
    batches = []
    def callback(samples):
        require(len({s['segment_id'] for s in samples}) == 1, 'Batch crosses a segment')
        require(all(s['rgb'].shape == (320, 320, 3) and s['rgb'].dtype == np.uint8 for s in samples), 'RGB contract')
        batches.append([s['frame_id'] for s in samples])
        return [dict(box=[50., 50., 150., 150.], score=.9) for _ in samples], {}
    sampler = TemporalSampler(320, 320, callback)
    static = np.full((320, 320, 3), 90, dtype=np.uint8)
    for fid, at in enumerate(pts):
        rgb = static.copy() if images is None else images[fid]
        sampler.consume(rgb, fid, at)
        rgb[:] = 255  # The decoder's reusable buffer must not be retained.
        require(sampler.tail is not None and np.any(sampler.tail['rgb'] != 255), 'Borrowed RGB buffer')
    receipt = sampler.finish()
    require(sampler.tail is None and sampler.previous_hsv is None and not sampler.pending, 'EOF RGB cleanup')
    require(receipt['rgb_cache_peak_arrays'] <= 4 and receipt['rgb_cache_peak_bytes'] <= 4*320*320*3, 'RGB cache bound')
    require(len({a['frame_id'] for a in sampler.anchors}) == len(sampler.anchors), 'Repeated frame evidence')
    require([f for b in batches for f in b] == [a['frame_id'] for a in sampler.anchors], 'Dropped or duplicated batch evidence')
    return sampler, receipt, batches


def sampling_checks():
    results = {}
    for rate, offset in ((25, 0.), (30, 7.3), (60, 0.)):
        pts = [offset+i/rate for i in range(round(12.08*rate)+1)]
        sampler, receipt, batches = sample(pts)
        targets = [offset+i*.48 for i in range(1+int((pts[-1]-offset)/.48))]
        expected = sorted({next(i for i, p in enumerate(pts) if p+1e-12 >= target) for target in targets} | {len(pts)-1})
        require([a['frame_id'] for a in sampler.anchors] == expected, 'First-at-target sampling')
        require(any(a['pts_seconds']-offset > 10 for a in sampler.anchors), 'Long video table coverage')
        results[str(rate)+'fps'] = dict(anchor_frames=expected, batches=batches,
            peak_rgb_arrays=receipt['rgb_cache_peak_arrays'], offset_seconds=offset)
    pts = [2., 2.11, 2.47, 2.4800000000001, 2.9, 3.03, 3.44, 3.6]
    sampler, receipt, batches = sample(pts)
    require([a['frame_id'] for a in sampler.anchors] == [0, 3, 5, 6, 7], 'VFR native target')
    results['vfr'] = dict(anchors=sampler.anchors, batches=batches)
    sampler, receipt, _ = sample([0., .48-5e-13, .96-5e-13, 1.])
    require([a['frame_id'] for a in sampler.anchors] == [0, 1, 2, 3], '1e-12 sampling tolerance')
    sampler, receipt, _ = sample([0., .48, 1.6, 1.61, 2.1])
    require([s['start_frame'] for s in sampler.segments] == [0, 2], 'Native gap segmentation')
    require(receipt['pts_gap_count'] == 1 and receipt['cut_count'] == 0, 'Gap/cut accounting')
    results['gap'] = receipt
    for name, pts in [('empty', []), ('single', [3.]), ('short', [3., 3.1])]:
        sampler, receipt, batches = sample(pts)
        require(receipt['anchor_images'] == len(pts), 'Short video unique evidence')
        results[name] = dict(anchor_images=receipt['anchor_images'], batches=batches)
    return results


def spatial_checks():
    config = old.Config()
    cases = [[], [dict(box=[50., 50., 150., 150.], score=.9) for _ in range(3)],
        [dict(box=[50.+i, 50.-i, 150.+i, 150.-i], score=.8) for i in range(3)],
        [dict(box=[0., 0., 100., 100.], score=.49) for _ in range(3)],
        [dict(box=[i*80., 50., 80.+i*80, 150.], score=.8) for i in range(3)]]
    events = [dict(frame_id=i, x=float(i*20), y=80.) for i in range(16)]
    for observations in cases:
        previous = old.build_prior(observations, 320, 320, 25., 25, config)
        current = build_spatial_prior(observations, 320, 320, config)
        require({k:v for k,v in previous.items() if k != 'reason'} ==
                {k:v for k,v in current.items() if k != 'reason'}, 'Old geometry values changed')
        require(old.select(events, previous, config)[0] == old.select(events, current, config)[0], 'Spatial selection changed')
    sampler, _, _ = sample([i/25 for i in range(76)])
    events = [SimpleNamespace(frame_id=i, x=300., y=300.) for i in range(76)]
    _, decision = runtime.retain_local_events(events, [i/25 for i in range(76)], sampler, 320, 320, config)
    for event, item in zip(events, decision['decisions']):
        p, validity = runtime.local_prior(event.frame_id/25, sampler.anchors, 320, 320, config)
        require(item['prior'] == p and item['anchor_frame_ids'] == validity['anchor_frame_ids'], 'Indexed nearest-three changed selection')
    anchor = lambda t: dict(frame_id=int(t*100), pts_seconds=t, box=[50.,50.,150.,150.], score=.9)
    for times, at, reason in [([0., .48], .2, 'insufficient_local_anchors'),
        ([0., .48, .96], 1., 'outside_observation_bracket'),
        ([0., .6, 1.21], .6, 'local_span_expired'),
        ([0., .1, .9], .1, 'local_anchor_gap')]:
        p, _ = runtime.local_prior(at, [anchor(t) for t in times], 320, 320, config)
        require(p['reason'] == reason, reason)
    return dict(spatial_equivalence_cases=len(cases), indexed_events=len(events), temporal_neutral_cases=4)


@dataclass
class Event:
    frame_id: int
    x: float
    y: float
    extra: str = 'retain original event and extra fields'


class Parent:
    def prepare(self, context):
        self.context = context
        self.prepares = getattr(self, 'prepares', 0)+1

    def reset(self, meta):
        self.native_pts = {}
        self.parent_finished = False

    def process_frame(self, rgb, meta):
        self.native_pts[meta['frame_id']] = meta['pts']
        if getattr(self, 'parent_fail', None) == 'process':
            raise RuntimeError('synthetic parent process failure')
        return []

    def finish_video(self, meta):
        self.parent_finished = True
        if getattr(self, 'parent_fail', None) == 'finish':
            raise RuntimeError('synthetic parent finish failure')
        return self.events


class Wrapped(runtime.TemporalTableMixin, Parent):
    pass


def lifecycle_checks():
    detector_class = runtime.TableDetector
    runtime.TableDetector = FakeDetector
    result = {}
    try:
        with tempfile.TemporaryDirectory(prefix='temporal_check_', dir=EXP/'code') as folder:
            instance = Wrapped()
            instance.prepare(SimpleNamespace(extra={}, info={}, output_dir=folder))
            detector = instance.table_detector
            for mode in ('usable', 'missing', 'weak', 'disagree', 'long', 'single', 'empty', 'zero_events', 'raise', 'parent_process', 'parent_finish'):
                pts = [i/25 for i in range(26)]
                if mode == 'long':
                    pts = [i/25 for i in range(303)]
                elif mode == 'single':
                    pts = [0.]
                elif mode == 'empty':
                    pts = []
                meta = SimpleNamespace(video_id=mode, width=320, height=320, n_frames=len(pts))
                instance.reset(meta)
                detector.mode = mode if mode in ('missing', 'weak', 'disagree', 'raise') else 'usable'
                instance.parent_fail = mode.removeprefix('parent_') if mode.startswith('parent_') else None
                frame_id = 275 if mode == 'long' else 0 if len(pts) <= 1 else 12
                inside, outside = Event(frame_id, 100., 100.), Event(frame_id, 300., 300.)
                instance.events = [] if mode in ('empty', 'zero_events') else [inside, outside]
                try:
                    for fid, at in enumerate(pts):
                        instance.process_frame(np.full((320, 320, 3), 90, np.uint8), dict(frame_id=fid, pts=at))
                    selected = instance.finish_video(meta)
                except RuntimeError:
                    require(mode in ('raise', 'parent_process', 'parent_finish'), 'Unexpected runtime failure')
                    require(not instance.table_samples.pending and instance.table_samples.tail is None, 'Exception cleanup')
                    result[mode] = 'expected failure cleaned'
                    continue
                require(instance.parent_finished, 'Complete parent finish was not called')
                expected = [inside] if mode in ('usable', 'long') else instance.events
                require(len(selected) == len(expected) and all(a is b for a,b in zip(selected, expected)), 'Original event/field preservation or fallback')
                receipt = json.loads((Path(folder)/'table_guard_temporal_v001'/(mode+'.json')).read_text())
                require(not instance.table_samples.anchors and instance.table_samples.previous_hsv is None, 'Post-finish cleanup')
                require(receipt['evidence']['cost'].get('image_count', 0) ==
                        receipt['evidence']['anchor_images']+receipt['evidence']['cost'].get('padding_images', 0), 'Padding counted as independent evidence')
                result[mode] = dict(selected=len(selected), anchors=receipt['evidence']['anchor_images'],
                    forward_calls=receipt['evidence']['cost'].get('forward_calls', 0),
                    usable_events=receipt['decision']['usable_events'])
                try:
                    instance.finish_video(meta)
                    raise AssertionError('Double finish accepted')
                except ValueError:
                    pass
            instance.reset(SimpleNamespace(width=320, height=320))
            instance.process_frame(np.zeros((320,320,3), np.uint8), dict(frame_id=0, pts=0.))
            previous = instance.table_samples
            instance.reset(SimpleNamespace(width=320, height=320))
            require(not previous.pending and previous.tail is None, 'Reset with pending image cleanup')
            require(instance.table_detector is detector and instance.prepares == 1, 'Resident model lifecycle')
    finally:
        runtime.TableDetector = detector_class
    return result


def scene_checks():
    dark = np.full((320,320,3), 10, np.uint8)
    bright = np.full_like(dark, 210)
    sampler, receipt, _ = sample([0., .04, .08, .12], [dark.copy(), bright.copy(), dark.copy(), dark.copy()])
    require([s['start_frame'] for s in sampler.segments] == [0,1,2], 'Short cutaway/return suppressed')
    events = [Event(i, 300., 300.) for i in range(4)]
    selected, detail = runtime.retain_local_events(events, [0., .04, .08, .12], sampler, 320,320, old.Config())
    require(len(selected) == 4 and detail['usable_events'] == 0, 'Cross-segment stale evidence')
    # Stable evidence resumes after a cut, without imposing a silent frame period.
    frames = [dark.copy() for _ in range(26)]+[bright.copy() for _ in range(26)]
    sampler, _, _ = sample([i/25 for i in range(52)], frames)
    selected, detail = runtime.retain_local_events([Event(26,300.,300.), Event(38,300.,300.)],
        [i/25 for i in range(52)], sampler,320,320,old.Config())
    require(not selected and all(d['segment_id'] == 1 and min(d['anchor_frame_ids']) >= 26 for d in detail['decisions']), 'Fresh segment evidence did not recover')
    moving = []
    for i in range(30):
        frame = dark.copy(); frame[100:120, 50+i:70+i] = 210; moving.append(frame)
    _, natural, _ = sample([i/25 for i in range(30)], moving)
    require(natural['cut_count'] == 0, 'Small natural-like object movement became a cut')
    allowed = set(json.loads((ROOT/'experiments/20261102_research_foundation/data/development_videos.json').read_text())['video_ids'])
    require({'00_001','07_001'} <= allowed, 'Image probes outside development pool')
    def read(path):
        return cv2.cvtColor(cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    first_dir = ROOT/'团队标注_20261003/A_标注包/frames/00__00_001'
    pair = [first_dir/'000000.jpg', ROOT/'团队标注_20261003/A_标注包/frames/07__07_001/000000.jpg']
    pair_score = content_score(*(hsv_signature(read(p)) for p in pair))
    paths = [first_dir/f'{i:06d}.jpg' for i in range(31)]
    signatures = [hsv_signature(read(p)) for p in paths]
    scores = [content_score(a,b) for a,b in zip(signatures, signatures[1:])]
    return dict(short_cut_return_segments=receipt['segments'], recovery_after_cut=True,
        synthetic_movement_max_score=natural['maximum_content_score'],
        historical_similar_background_pair=dict(video_ids=['00_001','07_001'], score=pair_score,
            detected=pair_score >= 27., inputs=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in pair],
            meaning='Two actual allowed images concatenated as a challenge, not a measured natural transition'),
        actual_consecutive_movement=dict(video_id='00_001', frames=[0,30], maximum_score=max(scores),
            flagged_changes=sum(s >= 27. for s in scores), source_jpeg_sha256=[sha(p) for p in paths],
            meaning='31 existing consecutive development JPEGs; no labels or model predictions read'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    result = dict(schema='temporal_runtime_local_check.v1', sampling=sampling_checks(),
        spatial=spatial_checks(), lifecycle=lifecycle_checks(), scenes=scene_checks(),
        entrypoint_mro=[c.__module__ for c in Solution.mro()], model_forward_runs=0,
        scoring_runs=0, server_access=False, scope='Synthetic model/parent contracts and 121-allowlisted JPEG scene probes; not full inference FPS')
    result['source_sha256'] = {str(p.relative_to(ROOT)):sha(p) for p in sorted((PACKAGE/'table_guard_temporal_v001').glob('*.py'))}
    result['checker_sha256'] = sha(Path(__file__))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps(dict(passed=True, output=str(args.output), spatial=result['spatial'],
        lifecycle=result['lifecycle'], historical_pair=result['scenes']['historical_similar_background_pair'],
        movement_max=result['scenes']['actual_consecutive_movement']['maximum_score']), ensure_ascii=False))


if __name__ == '__main__':
    main()
