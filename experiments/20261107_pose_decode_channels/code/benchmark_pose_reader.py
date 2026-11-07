"""One fixed local reader ABBA, no models/labels/scoring/SSH or parameter search."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

if sys.version_info[:2] == (3, 13):
    sys.path.append('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps')
import av
AV_OPEN = av.open

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261107_pose_gap_runtime'
INNER = EXP / 'versions/v001/participant/pingpang/participant/pose_decode_v001'
BASE = OLD / 'versions/v001/participant/pingpang/participant/pose_gap_v001/visual.py'
PACKET = OLD / 'runs/packet_v002/bundle'
PUBLIC = OLD / 'runs/server_full_runtime_v001/collection_20261107T130024049993Z/extracted/runs/runtime_and_channels_v001/public15/POSE_GAP_A/pose_gap_v001'
PROTOCOL = EXP / 'analysis/reader_protocol_v002.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs():
    allowed_path = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
    first = ROOT / 'experiments/20261103_pose_evidence_probe/data/inputs_v001.json'
    extra = ROOT / 'experiments/20261107_pose_event_evidence/runs/missing_pose_preparation_v001/inputs_v001.json'
    index = PACKET / 'data/native_index.json'
    sources = [allowed_path, first, extra, index]
    allowed = set(read(allowed_path)['video_ids'])
    old, new = read(first), read(extra)
    assert len(allowed) == 121 and set(old['allowed_video_ids']) == allowed == set(new['allowed_video_ids'])
    targets = defaultdict(dict)
    for manifest in (old, new):
        for row in manifest['candidates']:
            vid, frame = row['video_id'], row['native_frame_id']
            assert vid in allowed and frame not in targets[vid]
            targets[vid][frame] = dict(frame_id=frame, pts_seconds=row['pts_seconds'], rgb_sha256=row['rgb_sha256'])
    assert sum(map(len, targets.values())) == 1184
    cases = []
    for video in old['videos']:
        vid = video['video_id']
        assert vid in allowed
        cases.append(dict(scope='development121', video_id=vid, video=video,
                          media_path=video['media_path'], targets=sorted(targets[vid].values(), key=lambda r:r['frame_id'])))
    for video in read(index)['clips']:
        vid = video['video_id']
        receipt = PUBLIC / (vid + '.json')
        sources.append(receipt)
        rows = [dict(frame_id=r['frame_id'], pts_seconds=r['pts_seconds'], rgb_sha256=r['rgb_sha256'])
                for r in read(receipt)['decisions']]
        cases.append(dict(scope='public15', video_id=vid, video=video,
            media_path=(PACKET / 'input' / video['path']).relative_to(ROOT).as_posix(), targets=rows))
    assert sum(len(c['targets']) for c in cases if c['scope']=='public15') == 105
    return cases, sources


class Profile:
    """Identical small proxy around both readers; RGB hashing is outside reader time."""
    def __init__(self):
        self.open_seconds = self.demux_decode_seconds = self.rgb_seconds = self.close_seconds = 0.
        self.opens = self.closes = self.decoded_frames = self.converted_frames = 0
        self.native = {}
        self.thread_before = self.thread_after = None

    def open(self, path):
        tick = time.perf_counter()
        self.container = AV_OPEN(path)
        self.open_seconds += time.perf_counter()-tick
        self.opens += 1
        self.streams = self.container.streams
        x = self.streams.video[0].codec_context
        self.thread_before = dict(type=str(x.thread_type), count=x.thread_count)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        tick = time.perf_counter()
        self.container.close()
        self.close_seconds += time.perf_counter()-tick
        self.closes += 1

    def decode(self, stream):
        iterator = self.container.decode(stream)
        while True:
            tick = time.perf_counter()
            try:
                frame = next(iterator)
            except StopIteration:
                self.demux_decode_seconds += time.perf_counter()-tick
                return
            self.demux_decode_seconds += time.perf_counter()-tick
            self.thread_after = dict(type=str(stream.codec_context.thread_type), count=stream.codec_context.thread_count)
            self.native[self.decoded_frames] = [frame.pts, str(frame.time_base)]
            self.decoded_frames += 1
            yield FrameProxy(frame, self)


class FrameProxy:
    def __init__(self, frame, profile):
        self.frame, self.profile = frame, profile

    def __getattr__(self, name):
        return getattr(self.frame, name)

    def to_ndarray(self, **kwargs):
        tick = time.perf_counter()
        result = self.frame.to_ndarray(**kwargs)
        self.profile.rgb_seconds += time.perf_counter()-tick
        self.profile.converted_frames += 1
        return result


def one(reader, case):
    profile = Profile()
    metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
    wanted = {r['frame_id']:r for r in case['targets']}
    frames, cached_differences = [], []
    av.open = profile.open
    try:
        iterator = reader(ROOT / case['media_path'], case['video'], wanted, metrics)
        try:
            for frame_id, rgb in iterator:
                digest = hashlib.sha256(rgb.tobytes(order='C')).hexdigest()
                reference = wanted[frame_id]
                assert tuple(rgb.shape) == (case['video']['height'], case['video']['width'], 3)
                assert case['video']['pts_seconds'][frame_id] == reference['pts_seconds']
                row = dict(frame_id=frame_id, pts_seconds=reference['pts_seconds'],
                    native_pts=profile.native[frame_id], rgb_sha256=digest,
                    prior_cached_rgb_equal=digest==reference['rgb_sha256'])
                frames.append(row)
                if not row['prior_cached_rgb_equal']:
                    cached_differences.append(dict(frame_id=frame_id, actual=digest, prior=reference['rgb_sha256']))
        finally:
            iterator.close()
    finally:
        av.open = AV_OPEN
    assert set(wanted) == {r['frame_id'] for r in frames}
    assert profile.opens == profile.closes == bool(wanted)
    assert profile.decoded_frames == metrics['decoded_frames'] == (max(wanted)+1 if wanted else 0)
    assert profile.converted_frames == len(wanted)
    return dict(scope=case['scope'], video_id=case['video_id'], target_frames=len(wanted),
        metrics=metrics, profile={k:v for k,v in vars(profile).items() if k not in ('container','streams','native')},
        frames=frames, prior_cached_differences=cached_differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--output', type=Path, default=EXP/'runs/reader_benchmark_v002')
    args = parser.parse_args()
    if args.prepare:
        cases, sources = inputs()
        for case in cases:
            assert sha(ROOT/case['media_path']) == case['video']['media_sha256']
        probe = Profile()
        with probe.open(str(ROOT/cases[0]['media_path'])) as container:
            next(container.decode(container.streams.video[0]))
        save(PROTOCOL, dict(schema='pose_reader_fixed_abba.v1', created_at_utc=datetime.now(timezone.utc).isoformat(),
            revision_note='v001 stopped before any arm completed: profiling proxy hid av package. Only profiler import wrapper repaired; same FRAME/4 reader and targets.',
            configuration=dict(candidate=dict(thread_type='FRAME',thread_count=4),baseline='Unmodified parent defaults',
                observed_baseline_thread_before=probe.thread_before,observed_baseline_thread_after=probe.thread_after,
                application_prefetch_frames=0,full_video_rgb_cache=False,frame_delay='At most codec-dependent finite frame-thread delay; complete file is available at finish_video.'),
            documentation=['https://pyav.org/docs/stable/cookbook/basics.html#threading',
                           'https://www.ffmpeg.org/doxygen/trunk/structAVCodecContext.html'],
            environment=dict(python=sys.version,av=av.__version__,av_libraries=av.library_versions,
                cpu_logical=os.cpu_count(),processor=platform.processor(),platform=platform.platform()),
            order=['OLD_A','FRAME4_A','FRAME4_B','OLD_B'],media_verified=True,cases=cases,
            source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__), BASE, INNER/'reader.py', INNER/'solution.py']},
            input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
            boundaries=dict(models=0,training=0,scoring=0,ssh=0,protected33=False,
                timing='Local CPU reader only, instrumented identically; not complete GPU FPS',
                cross_environment='Report cached RGB differences separately; do not assume FFmpeg versions match')))
        print(json.dumps(dict(prepared=True,protocol_sha256=sha(PROTOCOL),public_targets=105,development_targets=1184)))
        return
    protocol = read(PROTOCOL)
    for path,digest in {**protocol['source_sha256'],**protocol['input_sha256']}.items():
        assert sha(ROOT/path) == digest, path
    args.output.mkdir(parents=True,exist_ok=False)
    report = dict(completed=False,started_at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(PROTOCOL),
                  source_sha256=protocol['source_sha256'],
                  model_calls=0,training_runs=0,ssh_calls=0,scoring_runs=0,protected33_used=False)
    tick = time.perf_counter()
    try:
        old = load(BASE,'old_pose_reader').candidate_frames
        new = load(INNER/'reader.py','frame4_pose_reader').candidate_frames
        all_passes, baseline = {}, {}
        cases = sorted(protocol['cases'],key=lambda c:(c['scope']!='public15',c['video_id']))
        for arm in protocol['order']:
            rows = []
            for case in cases:
                result = one(old if arm.startswith('OLD') else new,case)
                key = case['scope']+':'+case['video_id']
                if arm=='OLD_A':
                    baseline[key] = result['frames']
                else:
                    assert result['frames'] == baseline[key], 'RGB/PTS/frame selection differs: '+key
                rows.append(result)
            save(args.output/(arm+'.json'),dict(arm=arm,rows=rows))
            summary = {}
            for scope in ('public15','development121'):
                selected = [r for r in rows if r['scope']==scope]
                summary[scope] = dict(videos=len(selected),targets=sum(r['target_frames'] for r in selected),
                    decoded_frames=sum(r['metrics']['decoded_frames'] for r in selected),
                    reader_seconds=sum(r['metrics']['decode_rgb_seconds'] for r in selected),
                    prior_cached_mismatches=sum(len(r['prior_cached_differences']) for r in selected),
                    **{field:sum(r['profile'][field] for r in selected) for field in
                        ('open_seconds','demux_decode_seconds','rgb_seconds','close_seconds')})
            all_passes[arm] = summary
            print(json.dumps(dict(arm=arm,summary=summary)),flush=True)
        # Empty request and interrupted generator must close immediately without an application queue.
        assert one(new,dict(scope='contract',video_id='empty',media_path='nonexistent',video={},targets=[]))['metrics']['decoded_frames']==0
        case = next(c for c in cases if len(c['targets'])>1)
        profile=Profile();metrics=dict(decoded_frames=0,decode_rgb_seconds=0.)
        av.open=profile.open
        try:
            iterator=new(ROOT/case['media_path'],case['video'],[r['frame_id'] for r in case['targets']],metrics)
            first,_=next(iterator);iterator.close()
            assert profile.closes==1 and profile.decoded_frames==first+1
        finally:
            av.open=AV_OPEN
        report.update(completed=True,passed=True,exit_code=0,all_rgb_pts_exact=True,
            prior_cached_all_rgb_equal=all(v['prior_cached_mismatches']==0 for p in all_passes.values() for v in p.values()),
            passes=all_passes,empty_no_open=True,early_close_passed=True,
            final_event_equivalence='Not rerun: no visual/head forward; parent weights, head and decisions inherited unchanged. Server final-output validation remains required.',
            timing_scope=protocol['boundaries']['timing'])
        save(EXP/'analysis/reader_benchmark_v002.json',report)
    except BaseException as error:
        report.update(passed=False,exit_code=1,error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        report.update(wall_seconds=time.perf_counter()-tick,finished_at_utc=datetime.now(timezone.utc).isoformat())
        save(args.output/'run_status.json',report)


if __name__=='__main__':
    main()
