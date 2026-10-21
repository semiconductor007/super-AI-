"""After output sealing, report predeclared interval coverage only."""
from pathlib import Path
import json,hashlib
from collections import defaultdict,Counter
from metrics import clusters,coverage
EXP=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 out=EXP/'runs/evaluation_v001';state=read(out/'run_status.json');assert state['status']=='ok' and state['completed_videos']==66
 seal=read(out/'seal.json');assert seal['protocol_sha256']==sha(EXP/'protocol.json')
 assert seal['prediction_sha256']==sha(out/'predictions.jsonl') and seal['parent_prediction_sha256']==sha(out/'parent_predictions.jsonl')
 assert sha(EXP/'prepared/labels.json')==read(EXP/'prepared/receipt.json')['label_sha256']
 predictions={}
 for arm,name in [('candidate','predictions.jsonl'),('parent','parent_predictions.jsonl')]:
  d=defaultdict(list)
  for line in (out/name).read_text().splitlines():
   p=json.loads(line);d[p['video_id']].append(p)
  predictions[arm]=d
 totals={role:{arm:Counter() for arm in predictions} for role in ['original_development','original_confirmation']};details=[]
 for rec in read(EXP/'prepared/labels.json')['segments']:
  groups,excluded=clusters(rec['events'],rec['unknown_frames']);events=[e for g in groups for e in g['events']];sid=rec['segment_id']
  row={}
  for arm in predictions:
   ps=predictions[arm][sid];q=coverage(events,ps);row[arm]=q
   totals[rec['role']][arm].update(outputs=len(ps),eligible_landings=q['eligible_landings'],covered_landings=q['one_to_one_covered_landings'],**q['categories'])
  details.append(dict(segment_id=sid,video_id=rec['video_id'],role=rec['role'],metrics=row,excluded_events=len(excluded)+len(rec['excluded_events'])))
 for role,expected in [('original_development',169),('original_confirmation',125)]:
  for arm,q in totals[role].items():assert q['eligible_landings']==expected,(role,arm,q);q['coverage_fraction']=q['covered_landings']/q['eligible_landings']
 result=dict(scope='One user-authorized post-freeze evaluation; known-event interval coverage only, no full F1, XY score or competition total',protocol_sha256=sha(EXP/'protocol.json'),previously_exposed=True,training_runs=0,totals=totals,segments=details,competition_score=None,competition_fps=None)
 (EXP/'analysis').mkdir(exist_ok=True);(EXP/'analysis/evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(totals,ensure_ascii=False))
if __name__=='__main__':main()
