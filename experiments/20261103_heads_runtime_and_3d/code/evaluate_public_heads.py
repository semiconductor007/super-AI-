"""Hash-gated public15 local reproduction; no fitting or matching-rule changes."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261103_public15_baseline/code/evaluate_public15.py'
OLD_SHA = '7a3991bb1fd75a30d75090bf6d17752a16b08c2216e866116cbad4d2822802d7'
ARMS = {'P1': 'participant.p1_pts_parallel:Solution', 'JOINT': 'participant.heads_joint:Solution', 'TCN': 'participant.heads_tcn:Solution'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def need(value, message):
    if not value: raise ValueError(message)


def event_payload(event):
    # The frozen loader attaches each file's physical line number for scoring
    # evidence. Deletion shifts those line numbers; all actual event fields stay.
    return {key: value for key, value in event.items() if key != '_line'}


def modules():
    need(sha(OLD) == OLD_SHA, 'Previously validated completion/timing helper changed')
    spec = importlib.util.spec_from_file_location('prior_public_checks', OLD)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    # This affects only receipt entry identity checks; frozen matching stays byte-identical.
    old.ENTRYPOINTS = dict(ARMS)
    runtime = EXP / 'versions/heads_runtime_v001/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.candidate_heads_2d_v001.features import extract_candidate
    from participant.heads_runtime_v001.stream import feature_sha
    return old, old.import_scorer(), extract_candidate, feature_sha


def flags(scores, mode):
    t = scores['tcn_scores']
    need(len(t) == 2 and all(math.isfinite(x) and 0 <= x <= 1 for x in t) and abs(sum(t)-1)<1e-5, 'Invalid TCN probabilities')
    td = t[1] > t[0]
    need(type(scores['tcn_delete']) is bool and scores['tcn_delete'] == td, 'TCN rule differs')
    if mode == 'tcn': return td
    m = scores['mlp_scores']
    need(len(m) == 3 and all(math.isfinite(x) and 0 <= x <= 1 for x in m) and abs(sum(m)-1)<1e-5, 'Invalid MLP probabilities')
    md = m[1] > m[0] and m[1] > m[2]
    need(scores['mlp_delete'] == md and scores['joint_delete'] == (td and md), 'Joint strict comparison differs')
    return td and md


def evaluate(run, output):
    need(not output.exists(), 'Preserve prior evaluation output')
    old, scorer, extract, feature_sha = modules()
    files = {}
    def watch(path):
        path = Path(path).resolve(); files[str(path)] = sha(path); return path
    watch(Path(__file__)); watch(OLD); watch(old.SCORER_PATH)
    manifest = watch(old.PREPARE / 'cache/public15/manifest.json')
    gt = watch(old.PREPARE / 'cache/public15/gt_public.jsonl')
    need(sha(manifest)==old.MANIFEST_SHA and sha(gt)==old.GT_SHA, 'Original public assets changed')
    by_id = old.check_manifest(load(manifest))
    batch = load(watch(run / 'batch_receipt.json'))
    need(batch['completed'] is True and batch['model_runs_started'] == 3, 'Three complete model runs required')
    need({r['arm'] for r in batch['arms']} == set(ARMS) and len(batch['arms']) == 3, 'Batch arms differ')
    final_manifest_path = watch(EXP / 'weights/final_v001/manifest.json')
    final_manifest_sha = sha(final_manifest_path)
    final_manifest = load(final_manifest_path)
    need(final_manifest['completed'] is True and final_manifest['model_fits'] == 2, 'Final weights incomplete')
    protocol_path = watch(EXP / 'data/heads_runtime_protocol_v001.json')
    protocol = load(protocol_path)
    runtime_manifest_path = EXP / 'versions/heads_runtime_v001/runtime_manifest.json'
    watch(runtime_manifest_path)
    runtime_sha = sha(runtime_manifest_path)
    need(protocol['runtime_manifest_sha256']==runtime_sha and protocol['head_weights_manifest_sha256']==final_manifest_sha,
         'Sealed runtime/final weight identities differ')
    need(batch['protocol_sha256']==sha(protocol_path) and batch['runtime_manifest_sha256']==runtime_sha,
         'Actual batch does not match local sealed source')
    runtime_root = runtime_manifest_path.parent/'participant'
    runtime_rows = load(runtime_manifest_path)['files']
    for row in runtime_rows:
        path = (runtime_root/row['path']).resolve()
        need(path.is_relative_to(runtime_root.resolve()) and path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],
             'Local sealed runtime asset changed')
    feature_files = list((EXP/'versions/heads_runtime_v001/participant/pingpang/participant/candidate_heads_2d_v001').glob('*.py'))
    feature_files += list((EXP/'versions/heads_runtime_v001/participant/pingpang/participant/heads_runtime_v001').glob('*.py'))
    for path in feature_files: watch(path)
    parent, arms, audit = None, {}, {}
    for arm in ARMS:
        folder = run / arm
        predpath, statuspath, receiptpath = [watch(folder / n) for n in ('predictions.jsonl', 'run_status.json', 'arm_receipt.json')]
        receipt, status = load(receiptpath), load(statuspath)
        need(receipt['protocol_sha256']==sha(protocol_path) and receipt['runtime_manifest_sha256']==runtime_sha,
             'Actual arm source/protocol mismatch')
        batch_arm = next(r for r in batch['arms'] if r['arm'] == arm)
        need(batch_arm['completed'] is True and batch_arm['receipt_sha256'] == sha(receiptpath), 'Batch/arm receipt link mismatch')
        pred = scorer.load_events(predpath, by_id)
        count = old.check_status(status, by_id, pred)
        timing = old.check_receipt(receipt, arm, sha(predpath), sha(statuspath), status)
        if arm == 'P1':
            parent = pred
        else:
            info = status['solution_info']['heads_runtime']
            mode = 'joint' if arm == 'JOINT' else 'tcn'
            need(info['mode'] == mode and info['manifest_sha256'] == final_manifest_sha and info['device']=='cpu', 'Actual final weight/mode mismatch')
            wanted = {(kind, item, final_manifest['models'][kind][item+'_sha256'])
                      for kind in (('tcn','mlp') if mode=='joint' else ('tcn',)) for item in ('model','normalization')}
            need({(x['kind'],x['asset'],x['sha256']) for x in info['assets']} == wanted, 'Loaded head asset identity mismatch')
            records, all_wait, all_latency = [], [], []
            validated = receipt['heads_runtime_validation']
            need(validated['verified'] is True, 'Server head postcheck was not completed')
            for vid, meta in by_id.items():
                diagnostic_path = watch(folder/'heads_runtime'/(vid+'.json'))
                need(sha(diagnostic_path)==validated['receipt_sha256'][vid], 'Downloaded diagnostic differs from server-verified original')
                d = load(diagnostic_path)
                need(d['video_id']==vid and d['mode']==mode and d['frames']==meta['n_frames'] and d['closed'] is True and d['pending']==0, 'Runtime lifecycle differs')
                need(d['detector_calls']==meta['n_frames'] and d['padding_calls']==1, 'Raw detector call coverage differs')
                need(d['parent_events']==len(parent[vid]) and len(d['decisions'])==len(parent[vid]), 'Parent candidate ledger differs')
                kept=[]
                for decision, event in zip(d['decisions'],parent[vid]):
                    need((decision['native_frame'],decision['x'],decision['y'])==(event['frame_id'],event['x'],event['y']), 'Parent event/frame/XY changed')
                    f=extract(d['observations'],event['frame_id'],d['native_pts'],meta['width'],meta['height'])
                    need(f['status_2d']=='available' and feature_sha(f)==decision['feature_sha256'], 'Runtime feature differs from full observation replay')
                    need(decision['slot_native_frames']==[s['native_frame'] for s in f['slots']], 'Physical slot selection changed')
                    need(type(decision['deleted']) is bool and decision['deleted']==flags(decision['scores'],mode), 'Actual deletion differs from frozen rule')
                    if not decision['deleted']: kept.append(event)
                    all_wait.append(decision['added_wait_seconds']); all_latency.append(decision['center_to_release_seconds'])
                need([event_payload(x) for x in kept]==[event_payload(x) for x in pred[vid]] and d['kept']==len(kept) and d['deleted']==len(parent[vid])-len(kept), 'Deletion-only output ledger mismatch')
                records.append({'video_id':vid,'parent':len(parent[vid]),'kept':len(kept),'deleted':d['deleted'], 'feature_seconds':d['feature_seconds'], 'head_seconds_including_thread_context':d['head_seconds_including_thread_context']})
            audit[arm]={'videos':records,'parent_outputs':sum(r['parent'] for r in records),'retained_outputs':sum(r['kept'] for r in records),
                        'feature_full_observation_replay_equal':True,'frame_xy_unchanged':True,'deletion_only':True,
                        'maximum_added_wait_seconds':max(all_wait,default=0),'maximum_center_to_release_seconds':max(all_latency,default=0),
                        'feature_seconds':sum(r['feature_seconds'] for r in records),'head_seconds_including_thread_context':sum(r['head_seconds_including_thread_context'] for r in records)}
        arms[arm]={'predictions_path':predpath,'status_path':statuspath,'timing':timing,'count':count}
    # Input bytes are sealed before the first real scoring call and rechecked after.
    source_seal = dict(files)
    results = {arm: scorer.evaluate(manifest,gt,x['predictions_path'],x['status_path']) for arm,x in arms.items()}
    for arm, result in results.items():
        need(result['performance']['complete_run_verified'] is True and result['aggregate_event_metrics']['predictions']==arms[arm]['count'], 'Frozen scorer completeness differs')
    need(source_seal == {path:sha(path) for path in source_seal}, 'Inputs changed during evaluation')
    output.mkdir(parents=True,exist_ok=False)
    summary={'schema':'heads_public15_three_arm_reproduction.v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Exposed public15 development regression, local reproduction only; not hidden official score or independent validation',
        'video_count':15,'frame_count':2109,'scoring_calls':3,'frozen_scorer_sha256':old.SCORER_SHA,
        'arms':{arm:{'entrypoint':ARMS[arm],'aggregate_event_metrics':r['aggregate_event_metrics'],'per_angle':r['per_angle'],
                     'scores_local_reproduction':r['scores'],'timing_and_resources':arms[arm]['timing'],'matched_error_summary':old.error_summary(r),'warnings':r['warnings']} for arm,r in results.items()},
        'runtime_contract_audit':audit,'models_invoked_by_evaluator':0,'training_runs':0,
        'limitations':['Same frozen frame/XY/ignore policy; not verified hidden scoring rules','Single sequential pass per arm; no causal speedup or variance guarantee','Fit uses development candidates; no new121 in-sample event F1 is used as generalization','3D not integrated in these two-dimensional runs']}
    for arm,r in results.items():old.save(output/(arm+'_score.json'),r)
    old.save(output/'summary.json',summary)
    old.save(output/'receipt.json',{'completed':True,'inputs_sha256':source_seal,'outputs_sha256':{p.name:sha(p) for p in output.iterdir() if p.is_file()},'scoring_calls':3,'model_forwards':0})
    print(json.dumps({'completed':True,'output':str(output),'arms':{k:{'events':v['aggregate_event_metrics'],'scores':v['scores_local_reproduction'],'fps':v['timing_and_resources']['framework_infer_fps']} for k,v in summary['arms'].items()}}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    evaluate(args.run_root.resolve(),args.output.resolve())
