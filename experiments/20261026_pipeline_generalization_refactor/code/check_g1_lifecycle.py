"""Actual parent/G1 lifecycle with fake perception and real frozen CPU heads.

No videos, labels, pretrained table/Z or ball model forwards. Perception stubs
provide deterministic synthetic observations; all original postprocessing runs.
"""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np


def package(name, path):
    m = ModuleType(name)
    m.__path__ = [str(path)]
    sys.modules[name] = m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    exp = a.workspace / 'experiments/20261026_pipeline_generalization_refactor'
    old_task = a.workspace / 'experiments/20261021_static_revisit/versions/v001/participant/pingpang'
    new_task = exp / 'versions/v001/participant/pingpang'
    sys.path.insert(0, str(new_task))
    package('life_old', old_task/'participant')
    package('life_new', new_task/'participant')
    calls = dict(fake_ball=0, fake_table=0, fake_z=0, actual_tcn=0, actual_mlp=0)
    metas = {}
    checks = []
    features_seen = {}

    def check(name, result, **details):
        assert result, name
        checks.append(dict(case=name, passed=True, **details))

    class Detector:
        def reset(self):
            self.i = 0

        def detect(self, rgb, width, height):
            calls['fake_ball'] += 1
            f = self.i-1
            self.i += 1
            if f < 0:
                return None
            return dict(x=(900.+3*f)*width/1920,
                        y=(450.+6*(8-abs((f % 16)-8)))*height/1080, conf=.93)

    class Locator:
        def __init__(self, *args):
            pass

        def locate(self, images):
            rows = []
            for image in images:
                h, w = image.shape[:2]
                rows.append(dict(box=[w*.25,h*.25,w*.75,h*.8],score=.95))
            return None, dict(observations=rows)

    def install_stubs(name):
        table_module = ModuleType(name+'.e06_v001.table')
        table_module.TableLocator = Locator
        sys.modules[table_module.__name__] = table_module
        models = ModuleType(name+'.z_auto_v001.models')
        quality_module = importlib.import_module(name+'.z_auto_v001.quality')

        class Table:
            def __init__(self, *args):
                pass

            def infer(self, rgb):
                calls['fake_table'] += 1
                h, w = rgb.shape[:2]
                points = quality_module.plane * [200.,150.] + [960.,550.]
                return points*[w/1920,h/1080], np.ones(13, bool), np.ones(13)

            def infer_reference(self, rgb):
                if getattr(self, 'force_unknown', False):
                    calls['fake_table'] += 1
                    return dict(geometry=dict(usable=False,reason='synthetic_occlusion'))
                p, visible, peak = self.infer(rgb)
                h, w = rgb.shape[:2]
                return dict(keypoints_xy=p.tolist(), visibility=visible.astype(int).tolist(),
                            raw_peak=peak.tolist(), geometry=quality_module.quality(p,visible,w,h))

        class Z:
            def __init__(self, *args):
                pass

            def predict(self, windows, table_xy, visibility, width, height):
                calls['fake_z'] += 1
                return [np.array([[.7,1.2,.02+abs(f-12)*.01] for f in w['frames']]) for w in windows]

        models.TableModel, models.ZModel = Table, Z
        sys.modules[models.__name__] = models
        reference = importlib.import_module(name+'.official_reference')

        def prepare_reference(self, context):
            self.det = Detector()
            self.traj = []
            self.last_emit = -10000
            context.info['backend'] = 'synthetic_perception_not_official_benchmark'

        reference.Solution.prepare = prepare_reference
        position = importlib.import_module(name+'.contact_position_v001.solution')
        position.install_position_forward = lambda z: dict(synthetic_test_only=True)
        runtime = importlib.import_module(name+'.contact_pair_v001.runtime')
        actual_features = runtime.make_features

        def capture_features(*args, **kwargs):
            x = actual_features(*args, **kwargs)
            features_seen.setdefault(name, []).append(x.copy())
            return x

        runtime.make_features = capture_features
        head_call = runtime.Head.select_cached

        def capture_tcn(self, *args, **kwargs):
            calls['actual_tcn'] += 1
            return head_call(self,*args,**kwargs)

        runtime.Head.select_cached = capture_tcn
        gate = importlib.import_module(name+'.ds_unified_v001.gate')
        mlp_call = gate.Gate.evaluate

        def capture_mlp(self, *args, **kwargs):
            calls['actual_mlp'] += 1
            return mlp_call(self,*args,**kwargs)

        gate.Gate.evaluate = capture_mlp

    install_stubs('life_old')
    install_stubs('life_new')
    Old = importlib.import_module('life_old.static_revisit_v001.solution').Solution
    New = importlib.import_module('life_new.generalization_geometry_v001.solution').Solution
    capture = cv2.VideoCapture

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

    cv2.VideoCapture = MetadataCapture
    rng = np.random.default_rng(2710)
    texture = cv2.GaussianBlur(rng.integers(0,256,(540,960),dtype=np.uint8),(3,3),0)
    test_outputs = []
    try:
        with tempfile.TemporaryDirectory(prefix='g1_lifecycle_') as tmp:
            tmp = Path(tmp)
            old, new = Old(), New()
            for solution, label in [(old,'old'), (new,'new')]:
                context = SimpleNamespace(output_dir=str(tmp/label), input_dir=str(tmp), info={})
                solution.prepare(context)
            for case, (width,height,count,container_fps) in enumerate(
                    [(1920,1080,31,24.96), (1280,720,31,24.96), (1920,1080,1,29.97)]):
                meta = SimpleNamespace(video_id=f'synthetic_{case}', path=f'synthetic_{case}.mp4',
                    width=width,height=height,n_frames=count,fps=25,container_fps=container_fps)
                metas[meta.path] = meta
                rgb = cv2.cvtColor(cv2.resize(texture,(width,height)),cv2.COLOR_GRAY2RGB)
                per_case = []
                captured = []
                for solution, label in [(old,'old'), (new,'new')]:
                    solution.reset(meta)
                    check(f'{label}_{case}_reset_clears_pipeline', solution.processed == 0 and not solution.finished)
                    for f in range(count):
                        out = solution.process_frame(rgb,dict(frame_id=f,pts=None,width=width,height=height))
                        assert out == []
                    final = [p.to_dict() for p in solution.finish_video(meta)]
                    per_case.append(final)
                    captured.append(features_seen['life_'+label][-1].copy())
                    check(f'{label}_{case}_finish_complete_and_idempotent',
                          solution.finished and solution.pipeline.registration is None or
                          solution.finished and solution.pipeline.registration.closed)
                    check(f'{label}_{case}_second_finish_empty', solution.finish_video(meta) == [])
                    check(f'{label}_{case}_physical_frame_and_native_xy', all(
                        0 <= p['frame_id'] < count and 0 <= p['x'] < width and 0 <= p['y'] < height
                        for p in final))
                    check(f'{label}_{case}_no_25fps_rejection', solution.actual_fps == container_fps)
                if width == 1920 and height == 1080:
                    check(f'1080p_case_{case}_all_30_head_features_exact', np.array_equal(*captured))
                    check(f'1080p_case_{case}_final_events_exact', per_case[0] == per_case[1])
                else:
                    check('720p_features_finite_shape', captured[1].shape == (count,30)
                          and np.isfinite(captured[1]).all())
                check(f'trace_case_{case}_final_identity_exact', len(new.g1_trace['final_event_ids']) == len(per_case[1]))
                check(f'trace_case_{case}_padding_excluded', all(r['input_frame_id'] != 0
                      for r in new.g1_trace['events'] if r['raw_observation_matches']))
                test_outputs.append(dict(case=case, dimensions=[width,height], frames=count,
                                         old_events=per_case[0], new_events=per_case[1]))
            # Re-run one synthetic video with tracing disabled; no perception
            # or algorithm parameters change, and earlier reset must not leak.
            meta = metas['synthetic_0.mp4']
            rgb = cv2.cvtColor(cv2.resize(texture,(meta.width,meta.height)),cv2.COLOR_GRAY2RGB)
            new.trace_enabled = False
            new.reset(meta)
            for f in range(meta.n_frames):
                new.process_frame(rgb,dict(frame_id=f,pts=None,width=meta.width,height=meta.height))
            without_trace = [p.to_dict() for p in new.finish_video(meta)]
            check('trace_disabled_predictions_exact', without_trace == test_outputs[0]['new_events'])
            check('trace_disabled_has_no_stale_state', new.g1_trace is None)
            # An interrupted video must close workers, then allow the next reset.
            new.reset(meta)
            new.process_frame(rgb,dict(frame_id=0,pts=None,width=meta.width,height=meta.height))
            try:
                new.process_frame(rgb[:1],dict(frame_id=1,pts=None,width=meta.width,height=meta.height))
            except ValueError:
                check('bad_frame_closes_registration_pipeline', new.pipeline.registration is None or
                      new.pipeline.registration.closed)
            else:
                raise AssertionError('Frame dimension failure was not propagated')
            new.trace_enabled = True
            new.engine.table.force_unknown = True
            new.reset(meta)
            for f in range(meta.n_frames):
                new.process_frame(rgb,dict(frame_id=f,pts=None,width=meta.width,height=meta.height))
            fallback = [p.to_dict() for p in new.finish_video(meta)]
            auto = new.event_diagnostics['automatic_z']
            check('unknown_geometry_neutral_z_fallback', auto['status'] == 'unknown_automatic_reference'
                  and auto['events'] == [] and auto['fused'] == auto['current_2d'])
            check('reset_after_failure_completes_and_traces', new.finished and new.g1_trace is not None)
            trace = new.g1_trace
            check('trace_all_output_identities_unique', len(set(trace['final_event_ids'])) == len(fallback))
            check('trace_contains_stage_decisions_and_exact_raw_points',
                  all(r['raw_observation_matches'] for r in trace['events'] if r['final_selected']) and
                  any(r['decisions'] for r in trace['events']))
    finally:
        cv2.VideoCapture = capture
    check('registration_workers_joined', not any(t.name == 'z_registration' for t in threading.enumerate()))
    result = dict(status='passed', checks=checks, check_count=len(checks), calls=calls,
        outputs=test_outputs, real_videos=0, labels=0, training=0, gpu=0,
        real_frozen_cpu_heads=True, actual_ball_table_z_models=False,
        limitations='Synthetic perception; not accuracy or full official inference/FPS evidence')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes((json.dumps(result,indent=2,ensure_ascii=False)+'\n').encode('utf8'))
    print(json.dumps(dict(status='passed',checks=len(checks),calls=calls)))


if __name__ == '__main__':
    main()
