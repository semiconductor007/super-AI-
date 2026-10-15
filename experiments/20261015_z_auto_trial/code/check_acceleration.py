"""Meaningful old/new numerical, image-registration and lifecycle checks.

CPU only. Uses real frozen observations and videos, never reads event GT.
Real z inference is compared twice; ball/table providers are saved actual outputs.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
import types
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def dump(p, value):
    p.write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def package(version, name):
    p = version/'participant/pingpang/participant/z_auto_v001'
    module = types.ModuleType(name)
    module.__path__ = [str(p)]
    sys.modules[name] = module
    return __import__(name+'.engine', fromlist=['Engine'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--phase', choices=['numeric', 'motion', 'lifecycle'], required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--local-dependencies', type=Path)
    ap.add_argument('--numeric-run', default='accel_numeric_v002')
    a = ap.parse_args()
    if a.local_dependencies:
        sys.path.insert(0, str(a.local_dependencies.resolve()))
    w = a.workspace
    e = w/'experiments/20261015_z_auto_trial'
    run = e/'runs'/a.run_id
    run.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', phase=a.phase, started_at=now(), videos=[])
    dump(run/'run_status.json', state)
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    old = package(e/'versions/v003', 'old_accel')
    new = package(e/'versions/v004', 'new_accel')
    inputs = e/'runs/full_v002/Fusion/diagnostics'
    manifest = read(w/'participant/pingpang/public_data/manifest.json')['videos']
    paths = {r['video_id']: r for r in read(w/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')}
    result = dict(phase=a.phase, torch=torch.__version__, opencv=cv2.__version__,
                  full_inference_FPS=None, event_GT_read=False, server_access=False,
                  workers=a.workers, videos=[], source_manifests={})
    result['local_extra_dependencies'] = str(a.local_dependencies) if a.local_dependencies else None

    class SavedTable:
        def __init__(self, diag):
            self.rows = diag['reference_review']
            self.i = 0

        def infer(self, image):
            r = self.rows[self.i]
            self.i += 1
            return np.array(r['keypoints_xy']), np.array(r['visibility'], bool), np.array(r['raw_peak'])

    class RecordingZ:
        def __init__(self, model):
            self.model = model
            self.calls = []
            self.values = []

        def predict(self, windows, xy, visible, width, height):
            self.calls.append([dict(xy=np.asarray(t['xy']).tolist(), times=np.asarray(t['times']).tolist(),
                                    frames=t['frames']) for t in windows])
            values = self.model.predict(windows, xy, visible, width, height)
            self.values = [v.copy() for v in values]
            return values

    try:
        if a.phase == 'numeric':
            old_install = __import__('old_accel.backend_compat', fromlist=['install']).install
            new_install = __import__('new_accel.backend_compat', fromlist=['install']).install
            safe_old = old_install(types.SimpleNamespace(), torch)
            safe_new = new_install(types.SimpleNamespace(), torch)
            attention = []
            torch.manual_seed(20261015)
            for dtype in ['none', 'bool', 'additive', 'finite_additive']:
                for padded in [False, True]:
                    q, k, v = [torch.randn(2, 2, 7, 8) for _ in range(3)]
                    mask = None
                    if dtype != 'none':
                        visible = torch.ones((2, 7), dtype=torch.bool)
                        if padded:
                            visible[0, 3:] = False
                            visible[1, 5:] = False
                        b = visible[:, None, :, None] & visible[:, None, None, :]
                        mask = b if dtype == 'bool' else torch.where(b, 0., -1e9 if dtype == 'finite_additive' else -math.inf)
                    x = safe_old(q, k, v, attn_mask=mask, dropout_p=0.)
                    y = safe_new(q, k, v, attn_mask=mask, dropout_p=0.)
                    assert torch.isfinite(x).all() and torch.isfinite(y).all()
                    assert torch.equal(x, y), (dtype, padded, (x-y).abs().max())
                    attention.append(dict(mask=dtype, padded=padded, exactly_equal=True))
            result['attention_cases'] = attention
            old_models = __import__('old_accel.models', fromlist=['ZModel'])
            new_models = __import__('new_accel.models', fromlist=['ZModel'])
            models = [old_models.ZModel('cpu', 16), new_models.ZModel('cpu', 16)]
            result['real_z_windows_per_arm'] = 0
            for entry in manifest:
                vid = entry['video_id']
                d = read(inputs/f'{vid}_events.json')
                z = d['automatic_z']
                regs = {r['frame_id']: r for r in z['registration']}
                traces = []
                for module, model in zip([old, new], models):
                    record = RecordingZ(model)
                    engine = module.Engine(SavedTable(z), record, a.workers)
                    def motion(gray, reference, xy, config, workers, frame_ids=None):
                        ids = sorted(regs) if frame_ids is None else sorted(set(frame_ids)|{reference})
                        return [regs[f] for f in ids]
                    engine.motion = motion
                    meta = types.SimpleNamespace(**entry)
                    times = np.arange(meta.n_frames)/z['actual_container_fps']
                    events, diag = engine.evaluate([None]*meta.n_frames,
                                                  {f: f for f in {meta.n_frames//2, meta.n_frames//4, 3*meta.n_frames//4, 0, meta.n_frames-1}},
                                                  d['raw_detections'], meta, times)
                    traces.append((events, diag, record))
                events0, diag0, record0 = traces[0]
                events1, diag1, record1 = traces[1]
                assert record0.calls == record1.calls, vid+' changed model inputs'
                assert diag0['reference_review'] == diag1['reference_review'], vid+' changed reference'
                assert diag0['windows'] == diag1['windows'], vid+' changed z values'
                assert diag0['candidates'] == diag1['candidates'] and events0 == events1
                fused0, additions0 = old.fuse(events0, z['current_2d'])
                fused1, additions1 = new.fuse(events1, z['current_2d'])
                assert fused0 == fused1 and additions0 == additions1
                maximum = max([float(np.max(abs(x-y))) for x, y in zip(record0.values, record1.values)] or [0.])
                assert maximum == 0.
                windows = [r for r in diag1['windows'] if r['status']=='inferred']
                dump(run/f'{vid}_z.json', dict(windows=record1.calls, positions=[v.tolist() for v in record1.values],
                                              z_events=events1, fused=fused1))
                row = dict(video_id=vid, z_windows=len(windows), model_inputs_exact=True,
                           z_values_exact=True, max_xyz_delta=maximum, events_exact=True,
                           fused_exact=True, same_as_saved_GPU_events=events1==z['events'])
                result['real_z_windows_per_arm'] += len(windows)
                result['videos'].append(row)
                state['videos'].append(row)
                dump(run/'run_status.json', state)
                print(json.dumps(row), flush=True)

        elif a.phase == 'motion':
            for entry in manifest:
                vid = entry['video_id']
                d = read(inputs/f'{vid}_events.json')
                z = d['automatic_z']
                if z['reference_frame'] is None:
                    continue
                p = Path(paths[vid]['path'])
                assert hashlib.sha256(p.read_bytes()).hexdigest() == paths[vid]['expected_sha256']
                cap = cv2.VideoCapture(str(p))
                gray = []
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    gray.append(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540)))
                cap.release()
                assert len(gray) == entry['n_frames']
                reference = z['reference_frame']
                table = next(r for r in z['reference_review'] if r['frame_id']==reference)['keypoints_xy']
                config = read(old.ROOT/'motion_config.json')
                eligible = [r['observed_frame_id'] for r in d['raw_detections']
                            if not r['center_is_padding'] and r['detection'] is not None and r['detection']['conf']>=.75]
                start = time.perf_counter()
                all_rows = old.register_frames(gray, reference, table, config, a.workers)
                old_sec = time.perf_counter()-start
                start = time.perf_counter()
                subset = new.register_frames(gray, reference, table, config, a.workers, frame_ids=eligible)
                new_sec = time.perf_counter()-start
                wanted = set(eligible)|{reference}
                assert subset == [r for r in all_rows if r['frame_id'] in wanted], vid+' changed registration'
                row = dict(video_id=vid, old_frames=len(all_rows), new_frames=len(subset),
                           kept_registration_exact=True, old_motion_seconds=old_sec, new_motion_seconds=new_sec,
                           input_sha256=paths[vid]['expected_sha256'])
                dump(run/f'{vid}_registration.json', dict(old=all_rows, new=subset))
                result['videos'].append(row)
                state['videos'].append(row)
                dump(run/'run_status.json', state)
                print(json.dumps(row), flush=True)
            result['timing_scope'] = 'Only local CPU image registration, not complete inference FPS or a server speed claim'

        else:
            numeric = e/'runs'/a.numeric_run
            assert read(numeric/'run_status.json')['status']=='ok'
            sys.path.insert(0, str(e/'versions/v004/participant/pingpang'))
            from participant.z_auto_v001.solution import Solution
            from participant.z_auto_v001.engine import Engine
            from participant.e05_gap_v001.solution import RecordingDetector
            from core.types import VideoMeta
            sol = Solution()
            for entry in manifest:
                vid = entry['video_id']
                d = read(inputs/f'{vid}_events.json')
                z = d['automatic_z']
                frozen = read(numeric/f'{vid}_z.json')
                class Detector:
                    def reset(self): self.i = 0
                    def detect(self, *args):
                        row = d['raw_detections'][self.i]
                        self.i += 1
                        return row['detection']
                class Prior:
                    def locate(self, *args):
                        return None, dict(observations=d['e06']['prior']['observations'])
                class ReplayZ:
                    def predict(self, windows, *args):
                        expected = frozen['windows'][0] if frozen['windows'] else []
                        assert [dict(xy=np.asarray(t['xy']).tolist(), times=np.asarray(t['times']).tolist(), frames=t['frames']) for t in windows] == expected
                        return [np.asarray(r) for r in frozen['positions']]
                engine = Engine(SavedTable(z), ReplayZ(), a.workers)
                regs = {r['frame_id']: r for r in z['registration']}
                engine.motion = lambda gray, reference, xy, config, workers, frame_ids=None: [regs[f] for f in sorted(set(frame_ids)|{reference})]
                sol.engine = engine
                sol.input_root = w
                sol.det = RecordingDetector(Detector())
                sol.locator = Prior()
                sol.output = run/'diagnostics'
                sol.output.mkdir(exist_ok=True)
                meta = VideoMeta.from_entry(dict(entry, path=paths[vid]['path']))
                sol.reset(meta)
                cap = cv2.VideoCapture(paths[vid]['path'])
                fid = 0
                while True:
                    ok, bgr = cap.read()
                    if not ok: break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    assert sol.process_frame(rgb, dict(frame_id=fid, width=meta.width, height=meta.height, video_id=vid, pts=None)) == []
                    fid += 1
                cap.release()
                assert fid == meta.n_frames
                writes = []
                original_write = Path.write_text
                def write(path, *args, **kwargs):
                    writes.append(path.name)
                    return original_write(path, *args, **kwargs)
                with patch.object(Path, 'write_text', write):
                    output = [p.to_dict() for p in sol.finish_video(meta)]
                assert output == frozen['fused']
                assert sol.det.rows == d['raw_detections']
                assert sol.event_diagnostics['automatic_z']['current_2d'] == z['current_2d']
                assert writes == [f'{vid}_events.json', f'{vid}_performance.json'], writes
                assert sol.finish_video(meta) == []
                row = dict(video_id=vid, frames=fid, predictions_exact=True, raw_detections_exact=True,
                           parent2d_exact=True, event_file_writes=1, repeat_finish_empty=True)
                result['videos'].append(row)
                state['videos'].append(row)
                dump(run/'run_status.json', state)
                print(json.dumps(row), flush=True)
            result['providers'] = 'Saved real ball, E06 table and registration; z outputs from completed real CPU numeric comparison; real decoded frames'
        state.update(status='ok', finished_at=now(), exit_code=0)
        result.update(status='ok', started_at=state['started_at'], finished_at=state['finished_at'])
        dump(run/'result.json', result)
        dump(e/'analysis'/f'{a.run_id}.json', result)
    except BaseException as ex:
        state.update(status='failed', finished_at=now(), exit_code=1, error=f'{type(ex).__name__}: {ex}')
        raise
    finally:
        dump(run/'run_status.json', state)
        (run/'exit_code.txt').write_bytes((str(state.get('exit_code'))+'\n').encode())


if __name__ == '__main__':
    main()
