"""Read-only diagnostics of coordinate repair on the fixed full-run schedule.

Uses labels as an explicit oracle for opportunity analysis, never predictions.
Does not bound a decoder change that regenerates event frames or filtering.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--scorer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    assert not a.output.exists(), 'Use a fresh output path'
    assert sha(a.scorer) == '2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    spec = importlib.util.spec_from_file_location('frozen_score', a.scorer)
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    exp = a.workspace / 'experiments/20261013_e03_e06_combo'
    run = exp / 'runs/full_v001'
    receipt = read(run / 'received_identity.json')
    for rel, expected in receipt.items():
        assert sha(run / rel) == expected, rel
    arm = run / 'Combo_v001'
    public = exp / 'versions/v001/participant/pingpang/public_data'
    manifest_path, gt_path = public / 'manifest.json', public / 'gt_public.jsonl'
    assert sha(manifest_path) == '2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
    assert sha(gt_path) == 'f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'
    report = sc.evaluate(manifest_path, gt_path, arm / 'predictions.jsonl', arm / 'run_status.json')
    original = read(arm / 'public_score.json')
    assert report['scores'] == original['scores']
    assert report['per_video'] == original['per_video']
    meta = {v['video_id']: v for v in read(manifest_path)['videos']}
    preds = sc.load_events(arm / 'predictions.jsonl', meta)
    gt = sc.load_events(gt_path, meta, ground_truth=True)
    result = dict(scope='reused public15; label-informed opportunity only; no candidate',
                  verified_received_files=len(receipt),
                  baseline=report['aggregate_event_metrics'], scores=report['scores'],
                  inputs={str(p.relative_to(a.workspace)) if p.is_relative_to(a.workspace) else str(p): sha(p)
                          for p in [manifest_path, gt_path, arm/'predictions.jsonl', arm/'run_status.json', a.scorer]},
                  fixed_event_time_only_tp_bound=0, fn_cases=[], displacement_diagnostics=[],
                  fn_stage_evidence_counts={},
                  interpretation='Existing TP/ignore predictions frozen for residual-FP repair. '
                  'Distance budgets allow arbitrary coordinate motion, not actual heatmap endpoints. '
                  'They are not predicted gains, nor a bound on rerunning event generation.')
    for v in report['per_video']:
        vid = v['video_id']
        diagnostic = read(arm/'diagnostics'/f'{vid}_events.json')
        valid = [g for g in gt[vid] if g['valid']]
        adjacency = [[i for i,g in enumerate(valid) if abs(p['frame_id']-g['frame_id'])<=1] for p in preds[vid]]
        result['fixed_event_time_only_tp_bound'] += len(sc.maximum_matching(adjacency, len(valid)))
        for g in valid:
            if g['_line'] not in v['fn_gt_lines']:
                continue
            near = []
            for p in preds[vid]:
                if abs(p['frame_id']-g['frame_id'])<=1:
                    dist = math.hypot(p['x']-g['x'], p['y']-g['y'])
                    near.append(dict(prediction_line=p['_line'], prediction_frame=p['frame_id'],
                                     distance_px=dist, required_motion_to_50px=max(0, dist-50),
                                     current_fp=p['_line'] in v['fp_prediction_lines'],
                                     current_ignored=p['_line'] in v['ignored_prediction_lines']))
            stages = {}
            for name, candidates in [
                ('combined_before_filter', diagnostic['combined_before_filter']),
                ('r_peaks_before_supplement', diagnostic['e03']['candidates']),
                ('r_scored_centers', diagnostic['e03']['centers'])]:
                stages[name] = [p['frame_id'] for p in candidates
                                if all(k in p for k in ('x','y')) and sc.matches(p,g)]
            if near:
                category = 'output_time_near_coordinate_mismatch'
            elif stages['combined_before_filter']:
                category = 'matching_prefilter_event'
            elif stages['r_peaks_before_supplement']:
                category = 'matching_r_peak_not_admitted'
            elif stages['r_scored_centers']:
                category = 'matching_r_center_not_peak'
            else:
                category = 'no_matching_r_scored_center'
            counts = result['fn_stage_evidence_counts']
            counts[category] = counts.get(category,0)+1
            blockers = []
            if category == 'matching_r_peak_not_admitted':
                for f in stages['r_peaks_before_supplement']:
                    for source, events in [('B0', diagnostic['baseline_events']),
                                           ('earlier_addition', [p for p in diagnostic['additions'] if p['frame_id']<f])]:
                        for p in events:
                            if abs(p['frame_id']-f) >= 10:
                                continue
                            matching_output = [q for q in preds[vid] if all(q[k]==p[k] for k in ('frame_id','x','y'))]
                            matched_lines = {q['prediction_line'] for q in v['matches']}
                            blockers.append(dict(candidate_frame=f,source=source,event=p,
                                survives_e06=bool(matching_output),
                                matched_valid_gt=any(q['_line'] in matched_lines for q in matching_output)))
            result['fn_cases'].append(dict(video_id=vid, angle=v['angle'], gt_line=g['_line'],
                gt_frame=g['frame_id'], nearby_predictions=near, stage_matches=stages,
                evidence_category=category, blockers=blockers))
    for budget in [0, 10, 25, 50, 100, None]:
        gain, angles, pairs = 0, [], []
        for angle in sc.ANGLES:
            counts = dict(tp=0, fp=0, fn=0)
            for v in report['per_video']:
                if v['angle'] != angle:
                    continue
                vid = v['video_id']
                fp = [p for p in preds[vid] if p['_line'] in v['fp_prediction_lines']]
                fn = [g for g in gt[vid] if g['_line'] in v['fn_gt_lines']]
                adj = [[j for j,g in enumerate(fn) if abs(p['frame_id']-g['frame_id'])<=1
                        and (budget is None or math.hypot(p['x']-g['x'],p['y']-g['y'])<=50+budget)] for p in fp]
                matched = sc.maximum_matching(adj, len(fn))
                n = len(matched)
                gain += n
                counts['tp'] += v['tp']+n
                counts['fp'] += v['fp']-n
                counts['fn'] += v['fn']-n
                pairs.extend(dict(video_id=vid, prediction_line=fp[i]['_line'], gt_line=fn[j]['_line']) for i,j in matched.items())
            angles.append(dict(angle=angle, **sc.prf(**counts)))
        points = sum(x['f1']*25 for x in angles)
        result['displacement_diagnostics'].append(dict(budget_px=budget, added_matches=gain,
            conditional_accuracy_out_of_75=points, conditional_delta=points-report['scores']['accuracy_out_of_75'],
            angles=angles, pairs=pairs))
    result['fn_with_time_near_prediction'] = sum(bool(x['nearby_predictions']) for x in result['fn_cases'])
    result['fn_without_time_near_prediction'] = sum(not x['nearby_predictions'] for x in result['fn_cases'])
    assert result['displacement_diagnostics'][0]['added_matches'] == 0
    assert len(result['fn_cases']) == 25
    assert report['aggregate_event_metrics']['tp'] == 67
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('inputs','fn_cases','displacement_diagnostics')},ensure_ascii=False))
    for row in result['displacement_diagnostics']:
        print(json.dumps({k:v for k,v in row.items() if k not in ('angles','pairs')}))
    for case in result['fn_cases']:
        if case['nearby_predictions']:
            print(json.dumps(case,ensure_ascii=False))

if __name__ == '__main__':
    main()
