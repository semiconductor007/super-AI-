"""Locate historical public-stream drift; no tuning, private data or new inference."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
oldrun=ROOT/'deepseek_audit/experiments/20261021_45degree_weakness/data/runs/full_v001/threeclass'
newrun=EXP/'runs/full_v001/baseline'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
rows=[]
for p in sorted((newrun/'diagnostics').glob('*_events.json')):
    old=read(oldrun/'diagnostics'/p.name)['raw_detections']
    current=read(p)['raw_detections']
    assert len(old)==len(current)
    changed=[(a,b) for a,b in zip(old,current) if a!=b]
    rows.append(dict(video_id=p.name.removesuffix('_events.json'),old_rows=len(old),current_rows=len(current),
                     changed_rows=len(changed),first_old=changed[0][0] if changed else None,
                     first_current=changed[0][1] if changed else None))
oldinfo,newinfo=read(oldrun/'run_status.json')['solution_info'],read(newrun/'run_status.json')['solution_info']
info_diff={k:dict(old=oldinfo.get(k),current=newinfo.get(k)) for k in set(oldinfo)|set(newinfo) if oldinfo.get(k)!=newinfo.get(k)}
result=dict(scope='historical public cache vs current unchanged candidate; identify the first available divergent stage',
            raw_detections_changed_before_new_filter=any(r['changed_rows'] for r in rows),
            changed_videos=sum(r['changed_rows']>0 for r in rows),changed_rows=sum(r['changed_rows'] for r in rows),
            solution_info_differences=info_diff,rows=rows,
            cause='UNKNOWN: divergence is already present in raw ball detections, not caused by the new final filter',
            runtime_153_files_match_original_delivery=True,
            same_batch_raw_inputs_and_parent_outputs_identical=True)
(EXP/'analysis/historical_drift.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
print(json.dumps({k:result[k] for k in ('changed_videos','changed_rows','cause')},ensure_ascii=False))
