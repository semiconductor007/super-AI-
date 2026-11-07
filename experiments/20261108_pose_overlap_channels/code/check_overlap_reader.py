"""One 1289-target content comparison and bounded-reader lifecycle checks."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import traceback
from types import SimpleNamespace

if sys.version_info[:2] == (3, 13):
    sys.path.append('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps')
import av
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261107_pose_decode_channels'
INNER = EXP / 'versions/v001/participant/pingpang/participant/pose_overlap_v001'
PROTOCOL = OLD / 'analysis/reader_protocol_v002.json'
REFERENCE = OLD / 'runs/reader_benchmark_v002/FRAME4_A.json'
BENCHMARK = OLD / 'code/benchmark_pose_reader.py'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lifecycle(reader):
    original_open = av.open
    main_thread = threading.get_ident()
    state = dict(opens=0, closes=0, worker_ids=[], converted=0)
    three_ready = threading.Event()

    class Frame:
        width, height, time_base, is_corrupt = 16, 12, Fraction(1, 25), False
        def __init__(self, i):
            self.pts = i
        def to_ndarray(self, format):
            assert format == 'rgb24'
            state['converted'] += 1
            if state['converted'] >= 3:
                three_ready.set()
            return np.full((12, 16, 3), self.pts, dtype=np.uint8)

    class Container:
        def __init__(self, fail_after=None):
            state['opens'] += 1
            state['worker_ids'].append(threading.get_ident())
            self.fail_after = fail_after
            self.streams = SimpleNamespace(video=[SimpleNamespace(codec_context=SimpleNamespace(thread_type=None, thread_count=0))])
        def __enter__(self):
            return self
        def __exit__(self, *unused):
            state['closes'] += 1
            assert threading.get_ident() == state['worker_ids'][-1] != main_thread
        def decode(self, stream):
            assert stream.codec_context.thread_type == 'FRAME' and stream.codec_context.thread_count == 4
            for i in range(10):
                if i == self.fail_after:
                    raise RuntimeError('injected decoder failure')
                yield Frame(i)

    video = dict(frame_count=10, width=16, height=12, pts_seconds=[i/25 for i in range(10)])
    try:
        av.open = lambda path: Container()
        empty_metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
        assert list(reader('unused', {}, [], empty_metrics)) == [] and state['opens'] == 0
        assert empty_metrics['producer_joined'] and not empty_metrics['producer_started']
        metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
        iterator = reader('fake', video, range(10), metrics)
        assert next(iterator)[0] == 0
        assert three_ready.wait(2), 'Producer did not reach the pending third RGB'
        started = time.perf_counter()
        iterator.close()
        early_close_seconds = time.perf_counter()-started
        assert early_close_seconds < 1 and state['opens'] == state['closes'] == 1
        assert metrics['producer_joined'] and state['converted'] == 3
        av.open = lambda path: Container(fail_after=2)
        failure_metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
        observed = []
        try:
            observed = list(reader('fake', video, range(10), failure_metrics))
            raise AssertionError('Producer error not propagated')
        except RuntimeError as error:
            assert str(error) == 'injected decoder failure'
        assert failure_metrics['producer_joined'] and state['opens'] == state['closes'] == 2
        assert not any(t.name == 'pose-overlap-reader' for t in threading.enumerate())
        return dict(empty_no_open=True, full_queue_early_close=True,
            producer_exception_propagated=True, worker_owns_open_close=True,
            threads_joined=True, early_close_seconds=early_close_seconds,
            queue_capacity=1, application_rgb_frames_bound=3)
    finally:
        av.open = original_open


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=EXP/'runs/overlap_checks_v001')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = dict(schema='pose_overlap_checks.v1', completed=False, passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(), model_calls=0, training_runs=0,
        scoring_runs=0, ssh_calls=0, protected33_used=False, performance_claim=False)
    try:
        protocol = read(PROTOCOL)
        assert sha(PROTOCOL) == read(OLD/'analysis/reader_benchmark_v002.json')['protocol_sha256']
        for rel, digest in {**protocol['source_sha256'], **protocol['input_sha256']}.items():
            assert sha(ROOT/rel) == digest, rel
        helper = load(BENCHMARK, 'old_reader_content_helper')
        module = load(INNER/'reader.py', 'pose_overlap_reader')
        report['source_sha256'] = {p.relative_to(ROOT).as_posix():sha(p)
            for p in [INNER/'reader.py',INNER/'solution.py',Path(__file__)]}
        report['lifecycle_checks'] = lifecycle(module.candidate_frames)
        reference = {(r['scope'],r['video_id']):r for r in read(REFERENCE)['rows']}
        rows = []
        cases = sorted(protocol['cases'],key=lambda c:(c['scope']!='public15',c['video_id']))
        assert len(cases) == 136 and sum(len(c['targets']) for c in cases) == 1289
        for case in cases:
            result = helper.one(module.candidate_frames, case)
            assert result['frames'] == reference[case['scope'],case['video_id']]['frames']
            assert not result['prior_cached_differences'] and result['metrics']['producer_joined']
            rows.append(result)
        assert not any(t.name == 'pose-overlap-reader' for t in threading.enumerate())
        save(args.output/'target_results.json', dict(rows=rows))
        report.update(completed=True, passed=True, exit_code=0, all_rgb_pts_exact=True,
            prior_cached_all_rgb_equal=True, targets_checked=1289, cases_checked=136,
            source_protocol=dict(path=PROTOCOL.relative_to(ROOT).as_posix(),sha256=sha(PROTOCOL)),
            original_frame_reference=dict(path=REFERENCE.relative_to(ROOT).as_posix(),sha256=sha(REFERENCE)),
            frame_results=dict(path=(args.output/'target_results.json').relative_to(ROOT).as_posix(),sha256=sha(args.output/'target_results.json')),
            all_real_reader_threads_joined=True, media_passes=1,
            semantics='decode_rgb_seconds aliases producer work; wait/queue/join are separate, no additive wall-time or full-FPS claim',
            final_event_equivalence='Visual/head not run; real server output equivalence remains pending')
    except BaseException:
        report.update(exit_code=1,error=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start)
        save(args.output/'run_status.json',report)
    save(EXP/'analysis/overlap_checks_v001.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','lifecycle_checks')},ensure_ascii=False))


if __name__ == '__main__':
    main()
