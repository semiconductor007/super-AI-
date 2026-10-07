"""Freeze the now-prepared GPU comparison; never overwrite earlier plans."""
import hashlib,json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
    target=EXP/'run_plan.json'
    if target.exists():raise FileExistsError('Run plan already exists')
    rows=read(ROOT/'experiments/20261007_tcn_controlled_trial/labels/reviewed_holdout.json')['clips']
    inputs=[ROOT/'experiments/20261007_tcn_controlled_trial/labels/reviewed_holdout.json']
    for row in rows:
        base=ROOT/'experiments/20261007_tcn_controlled_trial/runs/trial_v1_a0'
        inputs += [base/(row['clip_id']+'.json'),base/'diagnostics'/(row['clip_id']+'_events.json')]
    code=list((EXP/'code').glob('*.py'))
    code += list((ROOT/'participant/pingpang/participant/contact_rank_v4').glob('*.py'))
    code += list((ROOT/'participant/basketball/participant/contact_rank_v4').glob('*.py'))
    code += [ROOT/'participant/pingpang/participant/configs/contact_rank_v4.json']
    old=read(ROOT/'experiments/20261007_tcn_controlled_trial/analysis/source_lock.json')['files']
    base_hash={r['path']:r['sha256'] for r in old}
    base_hash['experiments/blurball_20260929/code/scoring/score.py']=read(EXP/'protocol.json')['source_hashes']['scorer']
    value=dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
               comparison='same-session old lazy candidate vs one wrist-aware ranking candidate, full official public runs; basketball adapter preserves reference',
               proxy='same detector caches, original cached poses plus pose inference on all missing candidate frames; nine already-reviewed clips are regression, not independent confirmation',
               runtime_source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in code},
               fixed_base_source_hashes=base_hash,proxy_input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
               gates=['two official integrity and environment checks pass','both task formats and full video counts pass','candidate public recomputed total exceeds same-session control','candidate full infer FPS >=50','confirmation proxy bounce F1 >= same-track baseline'],
               adoption='diagnostic gates do not authorize default replacement or establish independent hidden-test performance',
               estimated_server_minutes=[10,20],estimate_not_guarantee=True,new_training_runs=0,new_weight_downloads=0)
    target.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('GPU run plan frozen; new training 0')
