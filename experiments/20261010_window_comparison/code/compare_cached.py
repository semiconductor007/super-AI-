"""Compare existing full-video predictions only in the frozen completed scope."""
import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261009_continuous_review/code'))
import window_score as w


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write((json.dumps(obj, ensure_ascii=False, indent=2)+'\n').encode())


def verify_scope(c):
    meta, rows = w.verify(c, ROOT)
    parent = read(w.identity(c['parent_plan'], ROOT))
    original = read(w.identity(c['source_manifest'], ROOT))
    evidence = read(w.identity(c['evidence'], ROOT))
    w.identity(evidence['ledger_identity'], ROOT)
    ledger = evidence['ledger']['video_reviews']
    planned = {v['video_id']: v for v in parent['windows']}
    full_meta = {v['video_id']: v for v in original['videos']}
    excluded = {v['video_id']: v for v in c['excluded_windows']}
    if len(planned) != len(parent['windows']) or len(excluded) != len(c['excluded_windows']):
        raise ValueError('Duplicate parent or excluded video')
    if set(meta) & set(excluded) or set(meta) | set(excluded) != set(planned):
        raise ValueError('Scope must partition the original fixed plan')
    complete = {vid for vid in planned if ledger[vid]['unresolved_events'] == 0
                and ledger[vid]['annotation_completeness'].startswith('complete')
                and ledger[vid]['completed_full25FPS_visual_passes'] == 2}
    if set(meta) != complete or set(meta) != set(evidence['selected_ids']):
        raise ValueError('Must include EVERY completed original window')
    if c['excluded_windows'] != evidence['excluded_windows'] or evidence['candidate_predictions_read_before_freeze']:
        raise ValueError('Prediction-selected scope or inconsistent exclusions')
    for vid in meta:
        if rows[vid]['frame_range'] != planned[vid]['target_frame_range']:
            raise ValueError('Original fixed times changed')
        if any(meta[vid][k] != full_meta[vid][k] for k in ('fps', 'width', 'height', 'n_frames')):
            raise ValueError('Source metadata changed')
    for vid, e in excluded.items():
        if not e['reason'] or e['unresolved_events'] != ledger[vid]['unresolved_events'] or e['unresolved_events'] <= 0:
            raise ValueError('Exclusion needs actual unresolved evidence')
    # Frozen annotation assets must be verified before opening predictions.
    return meta, rows, full_meta


def checks(contract):
    verify_scope(contract)
    passed = ['unmodified_five_window_scope_accepted']
    mutations = [
        ('incomplete_review_rejected', lambda c: c['videos'][0].update(annotation_completeness='unknown')),
        ('unresolved_event_rejected', lambda c: c['videos'][0].update(unresolved_events=1)),
        ('single_pass_rejected', lambda c: c['videos'][0].update(reviews=c['videos'][0]['reviews'][:1])),
        ('GT_identity_change_rejected', lambda c: c['ground_truth'].update(sha256='0'*64)),
        ('missing_exclusion_rejected', lambda c: c.update(excluded_windows=[])),
        ('resolved_window_exclusion_rejected', lambda c: c['excluded_windows'][0].update(unresolved_events=0)),
        ('invented_exclusion_rejected', lambda c: c['excluded_windows'][0].update(video_id='not_in_parent')),
        ('parent_identity_change_rejected', lambda c: c['parent_plan'].update(sha256='0'*64)),
        ('source_identity_change_rejected', lambda c: c['source_manifest'].update(sha256='0'*64)),
        ('evidence_identity_change_rejected', lambda c: c['evidence'].update(sha256='0'*64)),
        ('changed_core_time_rejected', lambda c: c['videos'][0].update(frame_range=[1501,2000])),
    ]
    for name, mutate in mutations:
        c = copy.deepcopy(contract); mutate(c)
        try:
            verify_scope(c)
        except ValueError:
            passed.append(name)
        else:
            raise AssertionError(name)
    return dict(status='passed', cases=passed, count=len(passed),
        annotation_accuracy_certified=False, prediction_files_read=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    out = EXP / 'runs' / a.run_id
    if out.exists():
        raise FileExistsError(out)
    contract_path = EXP / 'analysis/five_window_contract.json'
    c = read(contract_path)
    check = checks(c)
    save(out / 'scope_checks.json', check)
    meta, rows, full_meta = verify_scope(c)
    scorer = w.load_scorer(a.mirror)
    gt = w.gate.load_external_gt(ROOT / c['ground_truth']['path'], meta, scorer, False)
    receipt = read(ROOT / 'experiments/20261008_detector_foundation/analysis/result_receipt_full_v2.json')
    groups = ('official_native', 'trained_with_ours', 'official_with_ours')
    reports = {}
    for group in groups:
        base = ROOT / f'experiments/20261008_detector_foundation/runs/full_v2/{group}_external'
        pred_path = base / 'predictions.jsonl'
        status_path = base / 'run_status.json'
        for path in (pred_path, status_path):
            expected = receipt['files'][path.relative_to(ROOT).as_posix()]['sha256']
            if w.gate.sha(path) != expected:
                raise ValueError('Historical input changed: ' + str(path))
        # Validate ALL records with the original six-video manifest. Extra test3
        # is parsed for format validation, but its events are never scored here.
        pred = scorer.load_events(pred_path, full_meta)
        runtime = scorer.runtime_report(read(status_path), list(full_meta.values()), sum(map(len, pred.values())))
        if not runtime['complete_run_verified']:
            raise ValueError('Historical inference incomplete: ' + str(runtime))
        results = {vid: w.score_window(pred[vid], gt[vid], rows[vid], scorer) for vid in meta}
        counts = [sum(v[k] for v in results.values()) for k in ('tp', 'fp', 'fn')]
        report = dict(metric='covered_window_f1', scope=c['scope'], by_video=results,
            pooled=scorer.prf(*counts), official_score=False, whole_video_f1=None,
            full_six_window_f1=None, unseen_test=False, inference_FPS=None,
            training_runs=0, inference_runs=0, excluded_windows=c['excluded_windows'],
            contract_sha256=w.gate.sha(contract_path), predictions_sha256=w.gate.sha(pred_path),
            run_status_sha256=w.gate.sha(status_path), source_manifest_sha256=c['source_manifest']['sha256'],
            scorer_sha256=w.gate.SCORER_SHA, window_helper_sha256=w.gate.sha(Path(w.__file__)),
            helper_sha256=w.gate.sha(Path(__file__)),
            caveat='Only100sec same-agent reviewed development windows. Existing full-video inference context, not clipped-input FPS. Not independently human-certified, unseen data or official hidden score.')
        save(out / group / 'metrics.json', report)
        reports[group] = report
    save(out / 'comparison.json', dict(status='ok', reports=reports, training_runs=0, GPU_runs=0,
        scope_check_count=check['count'], contract_sha256=w.gate.sha(contract_path)))
    save(out / 'run_status.json', dict(status='ok', exit_code=0, local_CPU_analysis=True,
        training_runs=0, GPU_runs=0, SSH_connections=0, date='2026-10-10'))
    print(json.dumps({g: r['pooled'] for g, r in reports.items()}, indent=2))


if __name__ == '__main__':
    main()
