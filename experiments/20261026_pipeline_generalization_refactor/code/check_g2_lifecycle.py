"""G1/G2 synthetic lifecycle, unchanged postprocessing, real frozen CPU heads.

Ball/table/Z perception and PyAV containers are deterministic test doubles.
No real video, event labels, pretrained perception inference, training or GPU.
"""
import argparse
import copy
from fractions import Fraction
import importlib
import json
from pathlib import Path
import sys
import threading
import traceback
from types import ModuleType, SimpleNamespace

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
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; use a new run path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = args.output.parent / 'synthetic_runtime'
    if work.exists():
        parser.error('Synthetic runtime directory already exists; use a new run directory')
    work.mkdir()
    experiment = args.workspace / 'experiments/20261026_pipeline_generalization_refactor'
    tasks = {'g2_parent': experiment / 'versions/v001/participant/pingpang',
             'g2_candidate': experiment / 'versions/v002/participant/pingpang'}
    sys.path.insert(0, str(tasks['g2_candidate']))
    calls = dict(fake_ball=0, fake_table=0, fake_z=0, actual_tcn=0,
                 actual_mlp=0, synthetic_pts_indexes=0, synthetic_pts_frames=0)
    checks, cases, feature_differences = [], [], []
    features, z_times, metas, native_pts = {}, {}, {}, {}
    solutions = []
    old_capture = cv2.VideoCapture
    old_av = sys.modules.get('av')
    result = dict(status='running', checks=checks, calls=calls, cases=cases,
        head_feature_differences=feature_differences, real_videos=0, labels=0,
        training=0, gpu=0, real_frozen_cpu_heads=True,
        actual_ball_table_z_models=False,
        limitations=['Synthetic RGB, perception and container PTS; no real-video decoder equivalence.',
                     'Table references deliberately unknown; no actual registration/Z model inference.',
                     'Real frozen CPU TCN and NumPy three-class heads execute on synthetic features.',
                     'Not evidence of accuracy, generalization, official GPU compatibility or FPS.'])

    def check(name, passed, **details):
        checks.append(dict(case=name, passed=bool(passed), **details))
        if not passed:
            raise AssertionError(name)

    class Detector:
        def __init__(self):
            self.schedule = None

        def reset(self):
            self.i = 0

        def detect(self, rgb, width, height):
            calls['fake_ball'] += 1
            frame = self.i - 1
            self.i += 1
            if frame < 0:
                return None
            if self.schedule is not None:
                point = self.schedule.get(frame)
                return None if point is None else dict(point)
            return dict(x=(900. + 3 * frame) * width / 1920,
                        y=(450. + 6 * (8 - abs((frame % 16) - 8))) * height / 1080,
                        conf=.93)

    class Locator:
        def __init__(self, *unused):
            pass

        def locate(self, images):
            return None, dict(observations=[dict(box=[im.shape[1] * .25,
                im.shape[0] * .25, im.shape[1] * .75, im.shape[0] * .8], score=.95)
                for im in images])

    class SyntheticContainer:
        def __init__(self, path):
            self.rows = native_pts[Path(path).name]
            self.streams = SimpleNamespace(video=[object()])

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            return False

        def decode(self, stream):
            for value in self.rows:
                calls['synthetic_pts_frames'] += 1
                value = Fraction(value)
                yield SimpleNamespace(pts=value.numerator,
                                      time_base=Fraction(1, value.denominator))

    fake_av = ModuleType('av')

    def open_synthetic(path):
        calls['synthetic_pts_indexes'] += 1
        return SyntheticContainer(path)

    fake_av.open = open_synthetic

    class MetadataCapture:
        def __init__(self, path):
            self.meta = metas[Path(path).name]

        def get(self, field):
            if field == cv2.CAP_PROP_FPS:
                return self.meta.container_fps
            if field == cv2.CAP_PROP_FRAME_COUNT:
                return self.meta.n_frames
            raise AssertionError(field)

        def release(self):
            pass

    def install_stubs(name, task):
        package(name, task / 'participant')
        table = ModuleType(name + '.e06_v001.table')
        table.TableLocator = Locator
        sys.modules[table.__name__] = table
        models = ModuleType(name + '.z_auto_v001.models')

        class Table:
            def __init__(self, *unused):
                pass

            def infer_reference(self, rgb):
                calls['fake_table'] += 1
                return dict(geometry=dict(usable=False,
                                          reason='synthetic_unknown_reference'))

        class Z:
            def __init__(self, *unused):
                pass

            def predict(self, *unused):
                calls['fake_z'] += 1
                raise AssertionError('Unknown reference must not invoke Z')

        models.TableModel, models.ZModel = Table, Z
        sys.modules[models.__name__] = models
        reference = importlib.import_module(name + '.official_reference')

        def prepare_reference(solution, context):
            solution.det = Detector()
            solution.traj = []
            solution.last_emit = -10000
            context.info['backend'] = 'synthetic_perception_not_official_benchmark'

        reference.Solution.prepare = prepare_reference
        position = importlib.import_module(name + '.contact_position_v001.solution')
        position.install_position_forward = lambda z: dict(synthetic_test_only=True)
        runtime = importlib.import_module(name + '.contact_pair_v001.runtime')
        ds_solution = importlib.import_module(name + '.ds_unified_v001.solution')
        features[name] = {'old_head': [], 'new_head': []}

        def capture_feature(function, head):
            def wrapped(*positional, **keywords):
                array = function(*positional, **keywords)
                features[name][head].append(array.copy())
                return array
            return wrapped

        runtime.make_features = capture_feature(runtime.make_features, 'old_head')
        ds_solution.make_features = capture_feature(ds_solution.make_features, 'new_head')
        tcn = runtime.Head.select_cached

        def capture_tcn(head, book, array, spatial, parents):
            if len(array):
                calls['actual_tcn'] += 1
            return tcn(head, book, array, spatial, parents)

        runtime.Head.select_cached = capture_tcn
        gate = importlib.import_module(name + '.ds_unified_v001.gate')
        evaluate = gate.Gate.evaluate

        def capture_mlp(head, array, *positional, **keywords):
            if len(array):
                calls['actual_mlp'] += 1
            return evaluate(head, array, *positional, **keywords)

        gate.Gate.evaluate = capture_mlp
        engine = importlib.import_module(name + '.z_auto_v001.engine')
        engine_evaluate = engine.Engine.evaluate
        z_times[name] = []

        def capture_z_time(engine_self, gray, references, raw, meta, times, **keywords):
            z_times[name].append(None if times is None else np.asarray(times).copy())
            return engine_evaluate(engine_self, gray, references, raw, meta, times, **keywords)

        engine.Engine.evaluate = capture_z_time

    def fixture(label, times, container_fps=25., declared_count=None):
        meta = SimpleNamespace(video_id=label, path=label + '.mp4', width=1920,
            height=1080, n_frames=len(times) if declared_count is None else declared_count,
            fps=25, container_fps=container_fps)
        metas[meta.path] = meta
        native_pts[meta.path] = list(times)
        (work / meta.path).touch(exist_ok=False)
        return meta

    def run(solution, name, meta, mode='none', schedule=None, tracing=True):
        starts = {head: len(values) for head, values in features[name].items()}
        solution.trace_enabled = tracing
        solution.reset(meta)
        check(meta.video_id + '_' + name + '_reset_clean',
              solution.processed == 0 and not solution.finished)
        if name == 'g2_candidate':
            check(meta.video_id + '_clock_reset_clean', solution.time2d_clock.values == [])
        solution.det.original.schedule = schedule
        rgb = np.zeros((meta.height, meta.width, 3), np.uint8)
        streaming_empty = True
        for frame in range(meta.n_frames):
            pts = None if mode == 'none' else float(native_pts[meta.path][frame])
            output = solution.process_frame(rgb, dict(frame_id=frame, pts=pts,
                width=meta.width, height=meta.height))
            streaming_empty = streaming_empty and output == []
        check(meta.video_id + '_' + name + '_stream_empty', streaming_empty)
        final = [point.to_dict() for point in solution.finish_video(meta)]
        check(meta.video_id + '_' + name + '_complete', solution.finished)
        check(meta.video_id + '_' + name + '_finish_idempotent', solution.finish_video(meta) == [])
        check(meta.video_id + '_' + name + '_physical_output', all(
            0 <= p['frame_id'] < meta.n_frames and 0 <= p['x'] < meta.width
            and 0 <= p['y'] < meta.height for p in final))
        captured = {head: [value.copy() for value in values[starts[head]:]]
                    for head, values in features[name].items()}
        check(meta.video_id + '_' + name + '_real_tcn_features',
              len(captured['old_head']) == 1 and captured['old_head'][0].shape == (meta.n_frames, 30))
        if name == 'g2_candidate':
            expected = [float(t) for t in native_pts[meta.path]]
            check(meta.video_id + '_input_pts_exact', solution.time2d_clock.values == expected)
            check(meta.video_id + '_physical_fid_minus_one_exact',
                len(solution.observations) == meta.n_frames - 1 and all(
                    row['frame_id'] == i and row['timestamp_sec'] == expected[i]
                    for i, row in enumerate(solution.observations)))
            contract = solution.event_diagnostics['generalization_time_v001']
            check(meta.video_id + '_contract_mixed_clock_disclosed',
                  contract['native_pts_consumers'] == ['E03', 'E05']
                  and contract['all_chain_clock_unified'] is False
                  and contract['head_input_values_may_change'] is True)
            check(meta.video_id + '_trace_state_matches_switch',
                  (solution.g1_trace is not None) == tracing)
            check(meta.video_id + '_output_restored', solution.output is not None)
        cases.append(dict(case=meta.video_id, runtime=name, pts_mode=mode,
                          frames=meta.n_frames, events=final, tracing=tracing))
        return dict(events=final, features=captured,
                    diagnostic=copy.deepcopy(solution.event_diagnostics),
                    z_times=z_times[name][-1].copy())

    def compare_features(label, left, right, exact=False):
        names = importlib.import_module('g2_candidate.contact_pair_v001.features').NAMES
        for head in ['old_head', 'new_head']:
            a, b = left['features'][head], right['features'][head]
            if not a and not b:
                continue
            check(label + '_' + head + '_same_capture_count', len(a) == len(b))
            for index, (before, after) in enumerate(zip(a, b)):
                delta = np.argwhere(before != after)
                changed = sorted({names[column] for _, column in delta})
                feature_differences.append(dict(case=label, head=head, call=index,
                    different_values=len(delta), columns=changed,
                    max_abs_difference=float(np.max(np.abs(before - after))) if before.size else 0.))
                if exact:
                    check(label + '_' + head + '_all_30_columns_exact', np.array_equal(before, after))
                else:
                    check(label + '_' + head + '_only_declared_upstream_features_change',
                          set(changed) <= {'e03_score', 'e03_score_known',
                                           'e03_candidate', 'parent_selected'})

    def close_spy(solution):
        state = {'calls': 0}
        original = solution.pipeline.close

        def close():
            state['calls'] += 1
            return original()

        solution.pipeline.close = close
        return state

    try:
        cv2.VideoCapture = MetadataCapture
        sys.modules['av'] = fake_av
        for name, task in tasks.items():
            install_stubs(name, task)
        Parent = importlib.import_module('g2_parent.generalization_geometry_v001.solution').Solution
        New = importlib.import_module('g2_candidate.generalization_time_v001.solution').Solution
        parent, new = Parent(), New()
        solutions.extend([parent, new])
        for solution, label in [(parent, 'parent'), (new, 'candidate')]:
            output = work / label
            output.mkdir()
            solution.prepare(SimpleNamespace(input_dir=str(work), output_dir=str(output), info={}))
        uniform = [Fraction(i, 25) for i in range(31)]
        meta = fixture('zero_origin_25fps', uniform)
        old = run(parent, 'g2_parent', meta)
        current = run(new, 'g2_candidate', meta)
        check('25fps_parent_final_events_exact', old['events'] == current['events'])
        compare_features('25fps_parent_equivalence', old, current, exact=True)
        check('25fps_legacy_z_times_exact', np.array_equal(old['z_times'], current['z_times']))
        check('25fps_actual_index_once', calls['synthetic_pts_indexes'] == 1)

        shifted = [Fraction(7) + value for value in uniform]
        meta = fixture('nonzero_origin', shifted)
        indexed = run(new, 'g2_candidate', meta)
        explicit = run(new, 'g2_candidate', meta, mode='explicit')
        check('nonzero_None_explicit_events_exact', indexed['events'] == explicit['events'])
        compare_features('nonzero_None_explicit', indexed, explicit, exact=True)
        check('nonzero_origin_not_normalized', new.time2d_clock.values[0] == 7.)

        irregular = [Fraction(3, 2)]
        for i in range(30):
            irregular.append(irregular[-1] + (Fraction(1, 5) if i == 10 else Fraction(1, 25)))
        meta = fixture('irregular_gap', irregular, container_fps=29.97)
        old = run(parent, 'g2_parent', meta)
        indexed = run(new, 'g2_candidate', meta)
        explicit = run(new, 'g2_candidate', meta, mode='explicit')
        check('irregular_None_explicit_events_exact', indexed['events'] == explicit['events'])
        compare_features('irregular_None_explicit', indexed, explicit, exact=True)
        compare_features('irregular_upstream_propagation', old, indexed)
        check('irregular_Z_retains_legacy_average_clock',
              np.array_equal(old['z_times'], indexed['z_times'])
              and np.array_equal(indexed['z_times'], np.arange(meta.n_frames) / 29.97))

        without_trace = run(new, 'g2_candidate', meta, tracing=False)
        check('diagnostic_switch_keeps_events', without_trace['events'] == indexed['events'])
        compare_features('diagnostic_switch', indexed, without_trace, exact=True)
        check('disabled_trace_no_stale_state', new.g1_trace is None)

        slow = [Fraction(25 * i, 624) for i in range(11)]  # 24.96Hz exact rationals.
        meta = fixture('actual_e03_time_gate', slow, container_fps=24.96)
        schedule = {2 * i: dict(x=900., y=y, conf=.93)
                    for i, y in enumerate([450., 466., 482., 466., 450.])}
        old = run(parent, 'g2_parent', meta, schedule=schedule)
        current = run(new, 'g2_candidate', meta, schedule=schedule)
        before = [p['frame_id'] for p in old['diagnostic']['e03']['candidates']]
        after = [p['frame_id'] for p in current['diagnostic']['e03']['candidates']]
        check('real_E03_function_obeys_native_80ms_gate', before == [4] and after == [],
              parent_candidates=before, native_candidates=after)
        compare_features('time_gate_head_propagation', old, current)
        check('time_gate_propagation_observed', any(r['case'] == 'time_gate_head_propagation'
              and r['different_values'] > 0 for r in feature_differences))

        short = fixture('one_frame_after_other_videos', [Fraction(91, 10)], container_fps=23.976)
        one = run(new, 'g2_candidate', short)
        check('one_frame_no_padding_observation', new.observations == [] and one['events'] == [])

        broken = fixture('index_length_failure', uniform[:-1], declared_count=31)
        new.reset(broken)
        spy = close_spy(new)
        before_calls = calls['fake_ball']
        try:
            new.process_frame(np.zeros((1080, 1920, 3), np.uint8),
                              dict(frame_id=0, pts=None, width=1920, height=1080))
        except ValueError as error:
            check('index_failure_closes_parent_pipeline', spy['calls'] > 0,
                  error=str(error))
        else:
            check('index_failure_propagated', False)
        check('index_failure_precedes_ball_call', calls['fake_ball'] == before_calls)

        meta = fixture('finish_length_failure', uniform)
        new.reset(meta)
        new.det.original.schedule = None
        rgb = np.zeros((1080, 1920, 3), np.uint8)
        for frame in range(5):
            new.process_frame(rgb, dict(frame_id=frame, pts=None, width=1920, height=1080))
        spy = close_spy(new)
        try:
            new.finish_video(meta)
        except ValueError as error:
            check('finish_count_failure_closes_parent_pipeline', spy['calls'] > 0,
                  error=str(error))
        else:
            check('finish_count_failure_propagated', False)

        meta = fixture('explicit_then_wrong_origin_None', uniform)
        new.reset(meta)
        new.process_frame(rgb, dict(frame_id=0, pts=12., width=1920, height=1080))
        spy = close_spy(new)
        try:
            new.process_frame(rgb, dict(frame_id=1, pts=None, width=1920, height=1080))
        except ValueError as error:
            check('mixed_clock_mismatch_closes_parent_pipeline', spy['calls'] > 0,
                  error=str(error))
        else:
            check('mixed_clock_mismatch_propagated', False)

        recovered = fixture('reset_after_failures', uniform)
        final = run(new, 'g2_candidate', recovered)
        check('reset_after_failures_restores_25fps_events', final['events'] == cases[1]['events'])
        check('both_real_frozen_CPU_heads_executed', calls['actual_tcn'] > 0 and calls['actual_mlp'] > 0)
        check('no_synthetic_Z_invocation_after_unknown_reference', calls['fake_z'] == 0)
        result['status'] = 'passed'
    except BaseException as error:
        result['status'] = 'failed'
        result['failure'] = dict(type=type(error).__name__, message=str(error),
                                 traceback=traceback.format_exc())
    finally:
        for solution in solutions:
            pipeline = getattr(solution, 'pipeline', None)
            if pipeline is not None:
                pipeline.close()
        cv2.VideoCapture = old_capture
        if old_av is None:
            sys.modules.pop('av', None)
        else:
            sys.modules['av'] = old_av
        joined = not any(t.name == 'z_registration' for t in threading.enumerate())
        checks.append(dict(case='registration_workers_joined', passed=joined))
        if not joined:
            result['status'] = 'failed'
        result['check_count'] = len(checks)
        with args.output.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
    print(json.dumps(dict(status=result['status'], checks=len(checks), calls=calls,
                          failure=result.get('failure')), ensure_ascii=False))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
