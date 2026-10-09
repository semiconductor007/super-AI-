"""Freeze all completed planned windows before accessing candidate predictions."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261009_continuous_review/code'))
import window_score as w


def asset(path):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=w.gate.sha(path))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write((json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode())


def main():
    old = ROOT / 'experiments/20261009_continuous_review'
    parent_path = ROOT / 'experiments/20261008_evaluation_recovery/review_plan.json'
    manifest_path = ROOT / 'datasets/openttgames/remaining6_prepared25_batch_v1/manifest.json'
    ledger_path = old / 'analysis/event_adjudication.json'
    policy_path = old / 'analysis/target_policy.json'
    plan = json.loads(parent_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    if ledger['candidate_model_outputs_read'] or ledger['publisher_event_labels_read']:
        raise ValueError('Annotation snapshot was not prediction hidden')
    meta = {v['video_id']: v for v in manifest['videos']}
    review = ledger['video_reviews']
    selected, excluded = [], []
    for window in plan['windows']:
        vid = window['video_id']; r = review[vid]
        if r['unresolved_events'] > 0:
            excluded.append(dict(video_id=vid, unresolved_events=r['unresolved_events'],
                reason='Unresolved edge classification; user explicitly deferred human review2026-10-09. Entire original20sec window excluded before prediction access.'))
            continue
        if not r['annotation_completeness'].startswith('complete') or r['completed_full25FPS_visual_passes'] != 2:
            raise ValueError('Unfinished review: ' + vid)
        a, b = window['target_frame_range']
        if r['reviewed_target_frame_range_half_open'] != [a - 1, b + 1]:
            raise ValueError('Boundary coverage mismatch')
        selected.append(window)
    if len(selected) != 5 or [e['video_id'] for e in excluded] != ['opentt_test3_25fps']:
        raise ValueError('Unexpected scope; review before freezing')
    verified_receipts = []
    for window in selected:
        vid = window['video_id']; n = int(vid.split('test')[1].split('_')[0])
        receipt_path = old / f'runs/review_v1/test{n}_full_readable_extraction.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        w.identity(dict(path=receipt['media'], sha256=receipt['media_sha256']), ROOT)
        a, b = window['target_frame_range']
        # Every frame, including idle time and exact boundary context, occurs once.
        seen = [f for im in receipt['sheets'] for f in im['frames']]
        if receipt['fps'] != 25 or not receipt['model_outputs_hidden'] or receipt['plan_sha256'] != w.gate.sha(parent_path) or receipt['source_frames'] != list(range(a - 1, b + 1)) or seen != receipt['source_frames']:
            raise ValueError('Incomplete/duplicate frame extraction: ' + vid)
        for im in receipt['sheets']:
            w.identity(im, ROOT)
        verified_receipts.append(asset(receipt_path))
        for p in (old / 'runs/review_v1/native_batch').glob(f'test{n}_*_receipt.json'):
            rec = json.loads(p.read_text(encoding='utf-8'))
            w.identity(dict(path=rec['media'], sha256=rec['media_sha256']), ROOT)
            w.identity(dict(path=rec['spec'], sha256=rec['spec_sha256']), ROOT)
            for proposal in rec['proposals']:
                for im in proposal['images']:
                    w.identity(im, ROOT)
            verified_receipts.append(asset(p))
    snapshot = EXP / 'analysis/frozen_review_evidence.json'
    write(snapshot, dict(date='2026-10-10', reviewer='Same Codex task; two passes are NOT independent human adjudication',
        ledger=ledger, ledger_identity=asset(ledger_path), target_policy=policy,
        parent_plan=asset(parent_path), source_manifest=asset(manifest_path),
        verified_extraction_receipts=verified_receipts, selected_ids=[v['video_id'] for v in selected],
        excluded_windows=excluded, candidate_predictions_read_before_freeze=False))
    scoped_plan = EXP / 'analysis/five_window_plan.json'
    write(scoped_plan, dict(schema_version=1, windows=selected, parent_plan=asset(parent_path),
        excluded_windows=excluded, selection_rule='All five reviewed windows with zero unresolved events, selected before prediction access; original fixed time ranges unchanged.',
        total_seconds=100, unseen_test=False))
    scoped_manifest = EXP / 'analysis/five_window_manifest.json'
    write(scoped_manifest, dict(name='five_completed_fixed_windows_development_diagnostic',
        videos=[{k: meta[v['video_id']][k] for k in ('video_id', 'fps', 'width', 'height', 'n_frames')} for v in selected]))
    points, rows = [], []
    for window in selected:
        vid = window['video_id']; r = review[vid]
        a, b = window['target_frame_range']
        for g in r['confirmed_tabletop_contacts']:
            f = g['native_frame']; bracket = g['native_bracket']
            if not bracket[0] <= f <= bracket[1] or bracket[1] - bracket[0] > 2:
                raise ValueError('Invalid narrow native event bracket')
            fid = math.floor(f * 25 / 120 + .5)
            if not a - 1 <= fid < b + 1:
                raise ValueError('GT outside reviewed context')
            if not (old / 'runs/review_v1/native_batch' / g['evidence']).is_file():
                raise ValueError('Missing event magnification')
            points.append(dict(video_id=vid, frame_id=fid, x=g['x'], y=g['y'], valid=g['valid'],
                native_frame=f, native_bracket=bracket, evidence=g['evidence'],
                position_uncertainty_pixels=g.get('position_uncertainty_pixels', None)))
        methods = ['Every contiguous25FPS frame including idle time, followed by native120FPS event magnification.', r['second_pass_method']]
        rows.append(dict(video_id=vid, frame_range=[a, b], reviewed_frame_range=[a-1, b+1],
            annotation_completeness='complete', unresolved_events=0, target_definition=policy['target'],
            reviews=[dict(status='completed', model_outputs_hidden=True,
                reviewer='Same Codex task', pass_number=i+1, method=m,
                frame_range=[a-1, b+1], evidence=asset(snapshot)) for i, m in enumerate(methods)]))
    gt = EXP / 'analysis/five_window_GT.jsonl'
    with gt.open('xb') as f:
        f.write((''.join(json.dumps(p, ensure_ascii=False)+'\n' for p in points)).encode())
    contract = dict(schema_version=1, metric='covered_window_f1',
        scope='Five completed fixed20sec windows,100sec total, development only; incomplete test3 entirely excluded.',
        manifest=asset(scoped_manifest), ground_truth=asset(gt), review_plan=asset(scoped_plan),
        parent_plan=asset(parent_path), source_manifest=asset(manifest_path),
        evidence=asset(snapshot), excluded_windows=excluded, videos=rows,
        full_six_window_result=None, official_score=False, unseen_test=False)
    w.verify(contract, ROOT)
    write(EXP / 'analysis/five_window_contract.json', contract)
    print(json.dumps(dict(frozen=True, windows=5, seconds=100,
        valid=sum(p['valid'] for p in points), ignored=sum(not p['valid'] for p in points),
        excluded=excluded, prediction_files_read=0)))


if __name__ == '__main__':
    main()
