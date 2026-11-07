"""One frozen development121 combination: MASKED_GAP minus saved pose rejects.

No model forward, fit, new admission or conflict selection. One strict score.
"""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
POSE = ROOT / 'experiments/20261107_pose_event_evidence'
EXT = POSE / 'runs/missing_pose_evaluation_v001'
GAP = ROOT / 'experiments/20261107_masked_gap_decision/runs/lofo_v001'
BASE = ROOT / 'experiments/20261105_coverage_aware_events/runs/lofo_v001/evaluation/window_dense_union'
TIMELINE = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json'
SCORER = ROOT / 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
TIMELINE_SHA = '6e20df307fa184e29ca933b66608e04075229d3e859ac206040d0ff7ef8fa32c'
SCORER_SHA = '051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return row['clip_id'], row['native_frame_id']


def hit_ids(score):
    return {row['event_id'] for row in score['matching']['pairs']}


def pairing(score):
    rows = {row['prediction_id']: row for row in score['event_outcomes']}
    return {key(rows[p['prediction_id']]): p['event_id'] for p in score['matching']['pairs']}


def compact(score):
    return dict(metrics=score['metrics_on_evaluable_regions'],
        total_predictions=score['total_predictions'], eligible_positive_events=score['eligible_positive_events'],
        unknown_excluded_predictions=score['unknown_excluded_predictions'],
        partial_positive_excluded_predictions=score['partial_positive_excluded_predictions'],
        source_macro_f1=sum(x['f1'] for x in score['per_camera_family'])/len(score['per_camera_family']),
        per_camera_family=score['per_camera_family'])


def compare(score, parent):
    current_hits, previous_hits = hit_ids(score), hit_ids(parent)
    by_family = {x['camera_family']: x for x in parent['per_camera_family']}
    return dict(delta={k: score['metrics_on_evaluable_regions'][k]-parent['metrics_on_evaluable_regions'][k]
                       for k in ('tp', 'fp', 'fn', 'f1')},
        recovered_events=len(current_hits-previous_hits), lost_events=len(previous_hits-current_hits),
        per_camera_family=[dict(camera_family=x['camera_family'],
            delta={k: x[k]-by_family[x['camera_family']][k] for k in ('tp', 'fp', 'fn', 'f1')})
            for x in score['per_camera_family']])


def execute(out, state):
    paths = [Path(__file__), POSE/'code/evaluate_missing_pose.py',
        POSE/'versions/v001/participant/pingpang/participant/pose_event_v001/model.py',
        POSE/'protocol_v001.json', POSE/'runs/lofo_v001/source_seal.json',
        POSE/'runs/dataset_v001/folds.json', EXT/'input_seal.json', EXT/'report.json', EXT/'run_status.json',
        EXT/'extended_pose_index.json', EXT/'trajectory_pose_combined_probabilities.npy',
        EXT/'has_valid_pose.npy', EXT/'trajectory_pose/deleted_outputs.json',
        EXT/'trajectory_pose/predictions.json', EXT/'trajectory_pose/strict.json',
        GAP/'predictions.json', GAP/'report.json', GAP/'strict.json',
        BASE/'predictions.json', BASE/'strict.json', TIMELINE, SCORER,
        ROOT/'experiments/20261102_research_foundation/data/development_videos.json']
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    require(sha(TIMELINE) == TIMELINE_SHA and sha(SCORER) == SCORER_SHA, 'Timeline or scorer changed')
    report, receipt, status = read(EXT/'report.json'), read(EXT/'input_seal.json'), read(EXT/'run_status.json')
    require(report['completed'] and status['exit_code'] == 0 and status['completed'], 'Pose extension incomplete')
    require(receipt['passed'] and receipt['heldout_source_routing_exact'] and
            receipt['original_OOF_fold_exports_identical'] and report['all_original_OOF_probabilities_reused_exact']
            and report['current_output_coverage'] == 763 and not report['normalization_refit'], 'Pose OOF routing is not sealed')
    for name in ('extended_pose_index.json', 'trajectory_pose_combined_probabilities.npy', 'has_valid_pose.npy',
                 'trajectory_pose/deleted_outputs.json', 'trajectory_pose/predictions.json', 'trajectory_pose/strict.json'):
        require(sha(EXT/name) == report['output_sha256'][name], 'Frozen pose export changed: '+name)
    source_seal = read(POSE/'runs/lofo_v001/source_seal.json')
    for path in (POSE/'runs/dataset_v001/folds.json', POSE/'protocol_v001.json',
                 POSE/'versions/v001/participant/pingpang/participant/pose_event_v001/model.py'):
        require(sha(path) == source_seal[path.relative_to(ROOT).as_posix()], 'Frozen pose source changed')
    require(read(POSE/'protocol_v001.json')['model']['classes'] == ['table_contact', 'racket_hit', 'background'], 'Class order changed')
    index = read(EXT/'extended_pose_index.json')
    probabilities = np.load(EXT/'trajectory_pose_combined_probabilities.npy', allow_pickle=False)
    valid = np.load(EXT/'has_valid_pose.npy', allow_pickle=False)
    require(len(index) == 1184 and probabilities.shape == (1184, 3) and valid.shape == (1184,)
            and np.isfinite(probabilities).all(), 'Expected1184 frozen score rows')
    folds = read(POSE/'runs/dataset_v001/folds.json')['folds']
    by_family = {f['held_out_family']: f for f in folds}
    require(len(by_family) == 10, 'Expected ten source-held-out folds')
    row_by_key = {}
    for i, row in enumerate(index):
        require(row['row_index'] == i, 'Pose row order differs')
        row_key = row['video_id'], row['native_frame_id']
        require(row_key not in row_by_key, 'Duplicate pose native frame')
        row_by_key[row_key] = i
        fold = by_family[row['source_family']]
        require(row['video_id'] in fold['held_out_video_ids'] and row['video_id'] not in fold['train_video_ids'], 'Pose row is not source-held-out')
        require(i in fold['held_out_rows'] if i < 921 else row['fold_id'] == fold['fold_id'], 'Extended pose source route differs')
    base, parent = read(BASE/'predictions.json'), read(GAP/'predictions.json')
    require(sha(GAP/'predictions.json') == read(GAP/'report.json')['predictions_sha256'], 'MASKED_GAP parent changed')
    baseline = {key(p): p for p in base}
    gap = {key(p): p for p in parent}
    require(len(baseline) == len(base) == 763 and len(gap) == len(parent) == 799 and set(baseline) <= set(gap), 'Parent membership differs')
    allowed = set(read(ROOT/'experiments/20261102_research_foundation/data/development_videos.json')['video_ids'])
    require(len(allowed) == 121 and {p['clip_id'] for p in parent} <= allowed, 'Non-development output')
    require(all(all(gap[k][field] == p[field] for field in ('clip_id','native_frame_id','frame_id','pts_seconds','x','y'))
                for k,p in baseline.items()), 'Original frame/PTS/XY changed')
    new_keys = set(gap)-set(baseline)
    require(len(new_keys) == 36 and not new_keys & set(row_by_key) and set(baseline) <= set(row_by_key), 'Gap/pose coverage differs')
    deleted = read(EXT/'trajectory_pose/deleted_outputs.json')
    deleted_keys = {(p['video_id'],p['frame_id']) for p in deleted}
    rejected_keys = {k for k in baseline if valid[row_by_key[k]] and probabilities[row_by_key[k],1] > .5}
    require(len(deleted) == len(deleted_keys) == 43 and deleted_keys == rejected_keys, 'Saved43 reject keys differ from frozen probabilities')
    require([p for p in base if key(p) not in deleted_keys] == read(EXT/'trajectory_pose/predictions.json'), 'Original pose result differs')
    predictions = [p for p in parent if key(p) not in deleted_keys]
    require(len(predictions) == 756 and all(gap[key(p)] == p for p in predictions)
            and new_keys <= {key(p) for p in predictions}, 'Combination changed or omitted retained records')
    save(out/'input_seal.json', dict(source_sha256=hashes, original_pose_rows=921, extension_rows=263,
        source_folds=10, routing_verified_rows=1184, existing_source_receipt_reused=True,
        deleted_original_keys=43, preserved_new_gap_keys=36, preserved_records_exact=True,
        threshold='has_valid_pose and p_racket_hit > 0.5', readmission=False,
        experiment_record_sha256_at_start=sha(EXP/'实验记录.md')))
    save(out/'predictions.json', predictions)
    save(out/'deleted_outputs.json', [p for p in parent if key(p) in deleted_keys])
    # Every retained output is finalized and sealed before the single score call.
    saved_prediction_sha = sha(out/'predictions.json')
    timeline = read(TIMELINE)
    require({c['clip_id'] for c in timeline['clips']} == allowed, 'Timeline is not development121')
    spec = importlib.util.spec_from_file_location('frozen_pose_gap_scorer', SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    state['scoring_runs'] += 1
    result = scorer.evaluate(timeline, predictions, 0.)
    require(result['eligible_positive_events'] == 680, 'Evaluation population changed')
    save(out/'strict.json', result)
    parents = {'DENSE_UNION':read(BASE/'strict.json'), 'MASKED_GAP':read(GAP/'strict.json'),
               'POSE_FULL763':read(EXT/'trajectory_pose/strict.json')}
    gap_score, dense_score = parents['MASKED_GAP'], parents['DENSE_UNION']
    original_gap_recovered = hit_ids(gap_score)-hit_ids(dense_score)
    require(len(original_gap_recovered) == 13, 'Expected13 prior gap recoveries')
    before_pair, after_pair = pairing(gap_score), pairing(result)
    before_outcomes = {key(p):p['assessment'] for p in gap_score['event_outcomes']}
    after_outcomes = {key(p):p['assessment'] for p in result['event_outcomes']}
    original_new_tp_keys = {k for k in new_keys if before_outcomes[k] == 'tp'}
    require(len(original_new_tp_keys) == 14, 'Expected14 original gap TP outputs')
    gap_detail = [dict(video_id=k[0], frame_id=k[1], before=before_outcomes[k], after=after_outcomes[k],
        before_matched_event=before_pair.get(k), after_matched_event=after_pair.get(k),
        prediction_record_unchanged=True) for k in sorted(new_keys)]
    save(out/'gap_matching_details.json', gap_detail)
    save(out/'event_differences.json', {n:dict(recovered=sorted(hit_ids(result)-hit_ids(p)),
        lost=sorted(hit_ids(p)-hit_ids(result))) for n,p in parents.items()})
    summary = dict(schema='frozen_pose_gap_combination.v1', summary=compact(result),
        reused_parent_scores={n:compact(p) for n,p in parents.items()},
        comparisons={n:compare(result,p) for n,p in parents.items()},
        deleted_parent_output_assessments=dict(Counter(before_outcomes[k] for k in deleted_keys)),
        gap_retention=dict(original_gap_recovered_gt=13,
            recovered_gt_still_matched=len(original_gap_recovered & hit_ids(result)),
            recovered_gt_lost=len(original_gap_recovered-hit_ids(result)),
            all36_original_gap_records_preserved=True,
            original_gap_new_tp_outputs=14, original_new_tp_outputs_still_tp=sum(after_outcomes[k]=='tp' for k in original_new_tp_keys),
            original_new_tp_matched_gt_still_matched=sum(before_pair[k] in hit_ids(result) for k in original_new_tp_keys),
            original_new_tp_pairing_changes=sum(before_pair.get(k)!=after_pair.get(k) for k in original_new_tp_keys),
            new_output_assessments_before=dict(Counter(before_outcomes[k] for k in new_keys)),
            new_output_assessments_after=dict(Counter(after_outcomes[k] for k in new_keys)),
            original_new_tp_shared_with_dense_gt=sum(before_pair[k] in hit_ids(dense_score) for k in original_new_tp_keys),
            matching_note='14 original gap TP outputs include13 new GT recoveries and1 already-hit GT reassignment; output identity counts need not equal net event changes.'),
        source_sha256=hashes, predictions_sha256=saved_prediction_sha, strict_sha256=sha(out/'strict.json'),
        training_runs=0, model_forward_calls=0, scoring_runs=state['scoring_runs'], parent_score_calls=0,
        protected33_used=False, public15_used=False, network_calls=0, candidates_added=0, threshold_changes=0,
        exact_XY_score=None, full_video_fps=None,
        limitations=['Fixed development121 OOF cache combination, not a deployed end-to-end visual pipeline or independent test.',
            'Pose filters only the original763 outputs; all36 previously admitted gap outputs remain unchanged and unverified by same-frame pose.',
            'Earlier rejected gap candidates are not readmitted after pose deletion; no conflict reselection is performed.',
            'Time-only evaluation under existing source completeness declarations and unknown-region rules; gap XY and full runtime cost remain unverified.'])
    require(all(sha(ROOT/p)==digest for p,digest in hashes.items()), 'Frozen input or source changed during execution')
    require(sha(out/'predictions.json') == saved_prediction_sha, 'Sealed predictions changed')
    save(out/'report.json', summary)
    save(EXP/'analysis/pose_gap_v001.json', summary)
    print(json.dumps(dict(metrics=summary['summary']['metrics'], comparisons=summary['comparisons'],
                         gap_retention=summary['gap_retention']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    out = EXP/'runs/pose_gap_v001'
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), completed=False, exit_code=1,
        command=[sys.executable,*sys.argv], scoring_runs=0, model_forward_calls=0, training_runs=0,
        protected33_used=False, network_calls=0)
    with (out/'console.log').open('x',encoding='utf-8') as console, redirect_stdout(console), redirect_stderr(console):
        try:
            execute(out,state)
            state.update(completed=True,exit_code=0)
        except Exception:
            state['error']=traceback.format_exc()
            traceback.print_exc()
    state.update(ended_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start,
                 console_sha256=sha(out/'console.log'),script_sha256=sha(__file__))
    save(out/'run_status.json',state)
    (out/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='ascii')
    print(json.dumps(state,ensure_ascii=False))
    sys.exit(state['exit_code'])
