"""Replay frozen oracle MLPs; this is not new training or official scoring."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT/'experiments/20261003_A_agent_annotation/code'))
import local_pilot as pilot
from full_eval import validate, evaluate, decode, checks

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def aggregate(results):
    counts={k:sum(r[k] for r in results) for k in ('tp','fp','fn','unknown_predictions','predictions','unknown_frames','frames')}
    tp,fp,fn=(counts[k] for k in ('tp','fp','fn'))
    return dict(**counts,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

def main():
    checks()
    labels=json.loads((EXP/'A_reviewed_labels.json').read_text(encoding='utf-8'))
    assert labels['batch_complete'] and len(labels['clips'])==31
    by={c['clip_id']:c for c in pilot.DATA['clips']}
    progress=[]
    for row in labels['clips']:
        c=by[row['clip_id']];coverage=validate(row)
        assert pilot.sha(pilot.PACK/c['video'])==row['video_sha256']==c['video_sha256']
        assert set(i for a,b in row['inspected_ranges'] for i in range(a,b+1))==set(range(len(c['frames'])))
        for key in ('events','uncertain_intervals','verified_background_intervals'):
            for e in row[key]:
                assert e['timestamp_start']==c['frames'][e['start_frame_id']]['timestamp']
                assert e['timestamp_end']==c['frames'][e['end_frame_id']]['timestamp']
        progress.append(dict(clip_id=row['clip_id'],frames=len(coverage),events=len(row['events']),
            bounce=sum(e['event_type']=='bounce' for e in row['events']),racket=sum(e['event_type']=='racket' for e in row['events']),
            background_frames=int((coverage==1).sum()),event_frames=int((coverage==2).sum()),unknown_frames=int((coverage==3).sum())))
    dump(EXP/'analysis/progress.json',dict(requested_clips=31,completed_clips=31,batch_complete=True,
        completed=progress,remaining=[],totals={k:sum(r[k] for r in progress) for k in ('frames','events','bounce','racket','background_frames','event_frames','unknown_frames')},
        quality='agent visual review; not independent human or official exact-frame GT',label_sha256=sha(EXP/'A_reviewed_labels.json')))
    old=ROOT/'experiments/20261003_A_agent_annotation'
    protocol=json.loads((old/'analysis/local_protocol.json').read_text(encoding='utf-8'))
    rows=pilot.examples(protocol);reviewed={c['clip_id']:c for c in labels['clips']}
    out=EXP/'runs/frozen_replay_ablation_v3';out.mkdir(parents=True,exist_ok=False)
    results=[]
    for seed in protocol['config']['seed']:
        checkpoint=old/f'runs/local_oracle_v1/{seed}_labelled.npz'
        z=np.load(checkpoint);w=[z[f'w{i}'] for i in range(4)]
        metrics_path=old/f'runs/local_oracle_calibration_v2/{seed}_labelled_metrics.json'
        previous=json.loads(metrics_path.read_text(encoding='utf-8'))
        threshold=previous['threshold'];per=[]
        # Frozen original threshold/checkpoint. Same 25 clips isolate evaluation changes.
        for r in rows:
            _,lp=pilot.forward((r['x']-z['mean'])/z['std'],w)
            old_pred=pilot.decode(lp,r['t'],threshold)
            new_pred=decode(np.exp(lp),r['t'],threshold)
            peak_only=decode(np.exp(lp),r['t'],threshold,require_background_competition=False)
            row=reviewed[r['p']['clip_id']]
            per.append(dict(clip_id=row['clip_id'],split=r['p']['split'],
                original_decoder=evaluate(row,old_pred),revised_decoder=evaluate(row,new_pred),peak_only_decoder=evaluate(row,peak_only)))
        modes=('original_decoder','revised_decoder','peak_only_decoder')
        summary={split:{mode:aggregate([r[mode] for r in per if r['split']==split]) for mode in modes}
            for split in ('train','development_proxy','confirmation_proxy')}
        summary['all_common_25']={mode:aggregate([r[mode] for r in per]) for mode in modes}
        result=dict(seed=seed,threshold=threshold,checkpoint_path=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint),
            frozen_metrics_path=str(metrics_path.relative_to(ROOT)),frozen_metrics_sha256=sha(metrics_path),
            original_reported_weak_f1={s:previous[s]['f1'] for s in ('train','development_proxy','confirmation_proxy')},summary=summary,per_clip=per)
        dump(out/f'{seed}_metrics.json',result);results.append(result)
        print(seed,json.dumps(summary['confirmation_proxy']),flush=True)
    dump(out/'summary.json',dict(results=results,label_sha256=sha(EXP/'A_reviewed_labels.json'),
        scope='Frozen prior oracle-input MLP replay on common 25 clips; interval diagnostic, not competition score',
        training_runs=0,full_inference_runs=0,public_runs=0,server_used=False,
        caveats=['No new weights or threshold selection','Original source-group split is unverified match proxy',
            'Review used prior proposals as navigation; not independent validation','UNKNOWN outputs remain separately reported',
            'Six newly reviewed clips excluded from frozen replay to retain common-set comparison',
            'Oracle ball boxes and deployment detector tracks differ; no training benefit established']))
    dump(out/'run_status.json',dict(status='ok',exit_code=0,training_runs=0,reviewed_clips=31,replayed_clips=25,models=3,server_used=False))

if __name__=='__main__':main()
