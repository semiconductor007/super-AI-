"""CPU stage diagnosis. Never treats missing cached pose queries as accepted."""
import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
import numpy as np
from compare_cached import ROOT, EXP, read, save, verify_scope, w


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    out = EXP/'runs'/a.run_id
    if out.exists():
        raise FileExistsError(out)
    meta, rows, _ = verify_scope(read(EXP/'analysis/five_window_contract.json'))
    gt = [json.loads(s) for s in (EXP/'analysis/five_window_GT.jsonl').read_text().splitlines()]
    receipt = read(ROOT/'experiments/20261008_detector_foundation/analysis/result_receipt_full_v2.json')
    identities = {}
    def verified(path):
        rel = path.relative_to(ROOT).as_posix()
        digest = w.gate.sha(path)
        if digest != receipt['files'][rel]['sha256']:
            raise ValueError('Changed historical diagnostic: '+rel)
        identities[rel] = digest
        return path
    # Import only the existing numpy-only event code, no model/runtime imports.
    package = types.ModuleType('participant'); package.__path__ = []
    sys.modules['participant'] = package
    bounce = module('participant.bounce_events', a.mirror/'participant/pingpang/participant/bounce_events.py')
    events_path = ROOT/'participant/pingpang/participant/table_contact_v2/events.py'
    events = module('stage_events', events_path)
    guard_path = ROOT/'participant/pingpang/participant/table_guard_v1/guard.py'
    guard = module('stage_guard', guard_path)
    reports = {}
    for arm in ('trained_with_ours', 'official_with_ours'):
        result = {}
        for vid in meta:
            base = ROOT/f'experiments/20261008_detector_foundation/runs/full_v2/{arm}_external/diagnostics'
            log = read(verified(base/f'{vid}_events.json'))
            track = [json.loads(s) for s in verified(base/f'{vid}_track.jsonl').read_text().splitlines()]
            diag = log['diagnostics']; bounds = diag['table_bounds']
            guarded, decision = guard.guard_bounds(bounds, diag['table'])
            trajectory = np.array([[p['frame_id'], p['x'] if p['visible'] else np.nan,
                p['y'] if p['visible'] else np.nan, p['confidence']] for p in track], dtype=float)
            original, changed = [], []
            def capture(dst):
                def callback(candidates):
                    dst.extend(candidates)
                    return candidates, {}
                return callback
            events.detect_events(trajectory, bounds, 'independent_wrists', capture(original))
            events.detect_events(trajectory, guarded, 'independent_wrists', capture(changed))
            known = {int(f) for f in diag['candidate_filter']['poses']}
            details = []
            for g in gt:
                if g['video_id'] != vid or not g['valid']:
                    continue
                def time_near(seq):
                    return [p for p in seq if abs(p['frame_id']-g['frame_id']) <= 1]
                def matches(seq):
                    return [p['frame_id'] for p in time_near(seq)
                        if math.hypot(p['x']-g['x'], p['y']-g['y']) <= 50]
                near = time_near(track)
                visible = [p for p in near if p['visible']]
                new = time_near(changed)
                details.append(dict(gt=g,
                    gt_outside_original_bounds=bounds is not None and not(bounds[0]<=g['x']<=bounds[2] and bounds[1]<=g['y']<=bounds[3]),
                    original_candidate_matches=matches(original), guarded_candidate_matches=matches(changed),
                    guarded_temporal_candidate_count=len(new),
                    original_temporal_candidate_count=len(time_near(original)),
                    guarded_best_spatial_error=min((math.hypot(p['x']-g['x'],p['y']-g['y']) for p in new), default=None),
                    visible_track_nearby=len(visible),
                    track_best_spatial_error=min((math.hypot(p['x']-g['x'],p['y']-g['y']) for p in visible), default=None),
                    missing_cached_pose_queries=[p['frame_id'] for p in new if p['frame_id'] not in known]))
            result[vid] = dict(guard=decision,
                original_candidate_count=len(original), guarded_candidate_count=len(changed),
                gt_count=len(details), gt_outside_bounds=sum(d['gt_outside_original_bounds'] for d in details),
                original_candidate_supported_gt=sum(bool(d['original_candidate_matches']) for d in details),
                guarded_candidate_supported_gt=sum(bool(d['guarded_candidate_matches']) for d in details),
                guarded_temporally_supported_gt=sum(d['guarded_temporal_candidate_count']>0 for d in details),
                details=details)
        reports[arm] = result
    report = dict(status='ok', scope='Frozen five100s development windows only', by_arm=reports,
        diagnostic_input_sha256=identities,
        source_sha256={str(p):w.gate.sha(p) for p in (Path(__file__), Path(bounce.__file__), events_path, guard_path)},
        candidate_full_F1=None, inference_FPS=None, GPU_runs=0, training_runs=0,
        caveats=['Pre-pose candidate support is not final recall or a one-to-one event score.',
                 'Additional candidates need uncached pose inference and new NMS; no simulated final candidate result.',
                 'Guard does not detect a consistently predicted half table.',
                 'Coordinates remain native physical contact; GT and matching tolerance not modified.'])
    save(out/'stage_diagnosis.json', report)
    save(out/'run_status.json', dict(status='ok', exit_code=0, GPU_runs=0, training_runs=0))
    print(json.dumps({arm:{vid:{k:v for k,v in r.items() if k not in ('details','guard')}
        for vid,r in videos.items()} for arm,videos in reports.items()}, indent=2))


if __name__ == '__main__':
    main()
