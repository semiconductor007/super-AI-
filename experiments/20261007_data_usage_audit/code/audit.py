"""Audit historical data use; never relabel previously used clips as blind test."""
import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXP = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def digest_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return digest_stream(stream)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--history-root', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    if not args.run.replace('_', '').isalnum():
        raise ValueError('Invalid run ID')
    root, history = args.root.resolve(), args.history_root.resolve()
    out = EXP / 'runs' / args.run
    out.mkdir(parents=True, exist_ok=False)
    started, timer = now(), time.perf_counter()
    dump(out / 'run_status.json', dict(status='running', started_at=started))
    sources = {'audit_source': dict(actual_path=str(Path(__file__).resolve()), sha256=sha(Path(__file__)))}

    def load(rel):
        candidates = [p for p in [root / rel, history / rel] if p.is_file()]
        if not candidates:
            raise FileNotFoundError(rel)
        hashes = {sha(p) for p in candidates}
        if len(hashes) != 1:
            raise ValueError('Conflicting history copies: ' + rel)
        p = candidates[0]
        sources[rel] = dict(actual_path=str(p), sha256=next(iter(hashes)))
        return json.loads(p.read_text(encoding='utf-8'))

    try:
        ball = load('experiments/blurball_training_20260929/train_run/split.json')
        ball_cfg = load('experiments/blurball_training_20260929/train_run/config.json')
        ball_cache = load('experiments/blurball_training_20260929/train_run/cache_manifest.json')
        table = load('experiments/20261002_table_roi/training_samples.json')
        table_model = load('experiments/20261002_table_roi/model_provenance.json')
        exclusions = load('experiments/20261002_table_roi/data_exclusions.json')
        labels = load('experiments/20261007_team_event_pilot/labels/normalized_v2.json')
        inventory = load('experiments/20261003_event_pilot/analysis/dataset_inventory.json')
        event_fit = load('experiments/20261007_tcn_controlled_trial/labels/training_manifest.json')
        proxy = load('experiments/20261007_tcn_controlled_trial/labels/reviewed_holdout.json')
        a_review = load('experiments/20261003_A_full_review/A_reviewed_labels.json')
        partial_review = load('experiments/20261007_team_event_pilot/labels/reviewed_subset.json')
        rank = load('experiments/20261007_candidate_rank/protocol.json')
        comparison = load('experiments/20261007_candidate_rank/runs/full_v1/comparison.json')
        public = load('participant/pingpang/public_data/manifest.json')
        train, selection = set(ball['train_video_ids']), set(ball['validation_video_ids'])
        if train & selection or len(train) != ball_cfg['train_videos'] or len(selection) != ball_cfg['validation_videos']:
            raise ValueError('Ball partition inconsistent')
        split_content_hash = hashlib.sha256(json.dumps(ball, sort_keys=True).encode()).hexdigest()
        sources['experiments/blurball_training_20260929/train_run/split.json'].update(
            training_content_sha256=split_content_hash,
            training_hash_definition='sha256(json.dumps(split, sort_keys=True).encode()); original train.py line 347')
        train_source = history / 'experiments/blurball_training_20260929/code/training/train.py'
        sources['ball_training_hash_definition_source'] = dict(actual_path=str(train_source), sha256=sha(train_source))
        if split_content_hash != ball_cfg['split_sha256']:
            raise ValueError('Ball training split hash changed')
        if sources['experiments/20261007_team_event_pilot/labels/normalized_v2.json']['sha256'] != event_fit['source_label_sha256']:
            raise ValueError('Event source label hash changed')
        if sources['experiments/20261003_event_pilot/analysis/dataset_inventory.json']['sha256'] != labels['source_inventory_sha256']:
            raise ValueError('Source inventory hash changed')
        table_ids = {role: {r['video_id'] for r in table[role]} for role in ['train', 'validation']}
        if table_ids['train'] & table_ids['validation']:
            raise ValueError('Table partition overlap')
        for role in table_ids:
            if len(table_ids[role]) != table_model[role + '_videos']:
                raise ValueError('Table provenance count changed')
        cache = {r['video_id']: r for r in ball_cache}
        indexed = {r['clip_id']: r for r in inventory['clips']}
        fits = {r['clip_id']: r for r in event_fit['clips']}
        assessed = {r['clip_id']: r['split'] for r in proxy['clips']}
        visual = {r['clip_id'] for r in a_review['clips'] + proxy['clips'] + partial_review['clips']}
        clips = labels['clips']
        if len(clips) != 154 or len({r['clip_id'] for r in clips}) != 154:
            raise ValueError('Unexpected or duplicate clip inventory')
        if {r['clip_id'].split('__')[1] for r in clips} != train | selection:
            raise ValueError('Event/detector inventories differ')
        archive_sha = sha(args.archive)
        if archive_sha != 'c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17':
            raise ValueError('Original training archive hash mismatch')
        rows = []
        with zipfile.ZipFile(args.archive) as z:
            names = z.namelist()
            for r in sorted(clips, key=lambda c: c['clip_id']):
                cid = r['clip_id']; vid = cid.split('__')[1]; inv = indexed[cid]; cached = cache[vid]
                member = 'pp_train_data/' + cached['source_video_path']
                ann_member = 'pp_train_data/annotations/' + r['group'] + '/' + vid.split('_')[1] + '.json'
                annotation_bytes = z.read(ann_member)
                if hashlib.sha256(annotation_bytes).hexdigest() != cached['fingerprint']['annotation_sha256']:
                    raise ValueError('Annotation mapping changed: ' + cid)
                ann = json.loads(annotation_bytes)
                if ann['video_id'] != vid or ann['num_frames'] != r['frames'] or ann['num_frames'] != cached['num_frames']:
                    raise ValueError('Video/frame mapping inconsistent: ' + cid)
                with z.open(member) as f:
                    video_sha = digest_stream(f)
                if video_sha != r['video_sha256'] or video_sha != inv['video_sha256']:
                    raise ValueError('Original/annotation-package media differs: ' + cid)
                if vid in table_ids['train']:
                    table_role = 'gradient_training'
                elif vid in table_ids['validation']:
                    table_role = 'checkpoint_selection'
                elif vid in {x['video_id'] for x in exclusions}:
                    table_role = 'explicitly_excluded'
                else:
                    raise ValueError('Unaccounted table use: ' + cid)
                fitted = fits.get(cid)
                rows.append(dict(clip_id=cid, source_video_id=vid, directory_group=r['group'],
                                 confirmed_match_id=None, video_sha256=video_sha,
                                 frames=r['frames'], assignment=r['assignment'],
                                 ball_role='gradient_training' if vid in train else 'checkpoint_selection',
                                 table_role=table_role,
                                 event_tcn_role=('primary_gradient_training' if fitted['assignment'] in ['C', 'E']
                                                 else 'weak_gradient_training') if fitted else 'not_in_current_tcn_fit_manifest',
                                 declared_event_split=r['split'],
                                 known_prior_agent_visual_review=cid in visual,
                                 repeated_nine_clip_evaluation=assessed.get(cid),
                                 current_rank_full_evaluation=cid in assessed,
                                 primary_event_annotation=r['assignment'] in ['C', 'E'],
                                 independently_verified_event_gt=False,
                                 pretraining_overlap='UNKNOWN',
                                 prior_manual_or_unrecorded_use='UNKNOWN',
                                 clean_end_to_end_test_eligible=False))
        residual = [r for r in rows if r['ball_role'] == 'checkpoint_selection'
                    and r['table_role'] == 'checkpoint_selection'
                    and not r['known_prior_agent_visual_review']]
        summary = dict(training_archive_clips=len(rows), public_development_clips=len(public['videos']),
                       ball_roles=dict(Counter(r['ball_role'] for r in rows)),
                       table_roles=dict(Counter(r['table_role'] for r in rows)),
                       event_tcn_roles=dict(Counter(r['event_tcn_role'] for r in rows)),
                       known_prior_agent_visual_review=sum(r['known_prior_agent_visual_review'] for r in rows),
                       repeated_nine_clip_evaluation=sum(r['current_rank_full_evaluation'] for r in rows),
                       clean_end_to_end_test_clips=0,
                       lower_exposure_postprocessing_regression_clips=len(residual),
                       primary_annotation_regression_clips=sum(r['primary_event_annotation'] for r in residual),
                       regression_clip_ids=[r['clip_id'] for r in residual],
                       primary_regression_clip_ids=[r['clip_id'] for r in residual if r['primary_event_annotation']],
                       public_gt_informed_rule_design=True, clean_generalization_proven=False,
                       candidate_development_result=comparison,
                       conclusion='No untouched end-to-end test within the 154-clip archive. Residual clips can support disclosed component regression, not a blind system test.',
                       limitations=['Directory group independence has not been established.',
                                    'Upstream pretrained data overlap and unrecorded teammate use remain UNKNOWN.',
                                    'Current event labels are tentative/weak; no independent adjudicated spatial contact GT.',
                                    'The old nine-clip confirmation group includes detector training/selection data.'])
        result = dict(created_at=now(), source_archive_sha256=archive_sha,
                      sources=sources, summary=summary, clips=rows)
        dump(out / 'usage_ledger.json', result)
        dump(out / 'run_status.json', dict(status='ok', exit_code=0, started_at=started,
                                          finished_at=now(), elapsed_seconds=time.perf_counter() - timer,
                                          clips=len(rows), verified_archive_video_and_annotation_pairs=len(rows),
                                          ledger_sha256=sha(out / 'usage_ledger.json'),
                                          training_runs=0, gpu_runs=0, server_connected=False))
        print(json.dumps({k: v for k, v in summary.items() if k not in ['candidate_development_result', 'regression_clip_ids']},
                         ensure_ascii=False, indent=2))
    except Exception as exc:
        dump(out / 'run_status.json', dict(status='failed', exit_code=1, started_at=started,
                                          finished_at=now(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
