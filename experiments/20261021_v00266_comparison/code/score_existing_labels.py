"""Post-hoc internal F1 using existing annotations, under explicit completeness assumptions."""
import hashlib,importlib.util,json,math,re
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
from metrics import clusters
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def source_videos(path,allowed):
 active=False;parts=None
 with path.open(encoding='utf8') as stream:
  for line in stream:
   if not active:active=line.rstrip()=='  "videos": [';continue
   if parts is None:
    if line.rstrip() in ['  ]','  ],']:return
    assert line.rstrip()=='    {';parts=[line];continue
   parts.append(line)
   if line.rstrip() in ['    }','    },']:
    raw=''.join(parts).rstrip().rstrip(',');parts=None;vid=re.search(r'^\s*"video_id": "([^"]+)"',raw,re.M).group(1)
    if vid in allowed:yield json.loads(raw)
def match(events,ps,ignore,spatial):
 usable=[];ignore=set(ignore);missing=0
 for e in events:
  if spatial and e['xy'] is None:ignore.update(e['frames']);missing+=1
  else:usable.append(e)
 edges=[[i for i,p in enumerate(ps) if p['frame_id'] in e['frames'] and (not spatial or math.hypot(p['x']-e['xy'][0],p['y']-e['xy'][1])<=50)] for e in usable]
 occupied={}
 def augment(k,seen):
  for i in edges[k]:
   if i in seen:continue
   seen.add(i)
   if i not in occupied or augment(occupied[i],seen):occupied[i]=k;return True
  return False
 for k in range(len(usable)):augment(k,set())
 ignored=sum(i not in occupied and p['frame_id'] in ignore for i,p in enumerate(ps));tp=len(occupied)
 return Counter(tp=tp,fp=len(ps)-tp-ignored,fn=len(usable)-tp,ignored_predictions=ignored,eligible_gt=len(usable),missing_xy_gt=missing,predictions=len(ps))
def main():
 out=EXP/'runs/evaluation_v001';seal=read(out/'seal.json');assert seal['prediction_sha256']==sha(out/'predictions.jsonl')
 source=ROOT/'04_训练集事件标注_154段.json';assert sha(source)=='dd831b355926b1eee8521e8efafda60a02d4072288ce9b561898ac21f0646b76'
 protocol=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),authorization='User requests using existing Astra Ultra annotations without further labelling',post_hoc_metric=True,independent_blind_test=False,predictions_sha256=sha(out/'predictions.jsonl'),source_annotation_sha256=sha(source),source_code_sha256=sha(Path(__file__)),assumption='Existing annotation list is treated as complete outside its explicit uncertain/excluded intervals. Unmatched predictions there count as FP conditionally, not independently verified false events.',time_rule='Same eligible event bags as prior coverage; no extra frame tolerance',xy_rule='Existing x_estimate/y_estimate scaled from native dimensions to 1920x1080, Euclidean <=50 pixels; no prediction-based coordinate choice',ignore_rule='Existing unknown/excluded event frames; missing XY GT also excluded for spatial metric only',aggregation='Maximum one-to-one matching, pooled across clips and per original role. Not official angle-weighted score.',training=False,parameters_changed=False)
 p=EXP/'analysis/existing_labels_f1_protocol.json';assert not p.exists();save(p,protocol)
 allowed=set(read(EXP/'protocol.json')['evaluation_ids']);raw={v['video_id']:v for v in source_videos(source,allowed)};assert set(raw)==allowed
 spec=importlib.util.spec_from_file_location('authorized_selection',ROOT/'experiments/20261021_static_revisit/code/allowed_data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 remaining=set(read(ROOT/'experiments/20261016_event_verifier/analysis/split.json')['train'])
 full={v['video_id']:v for v in m.select_objects(ROOT/'experiments/20261016_event_verifier/prepared/dataset.json','videos',allowed,remaining)}
 metadata={s['segment_id']:s for s in read(out/'segments.json')};predictions={sid:[] for sid in metadata}
 for line in (out/'predictions.jsonl').read_text().splitlines():
  q=json.loads(line);predictions[q['video_id']].append(q)
 totals={mode:{role:Counter() for role in ['original_development','original_confirmation']} for mode in ['time_interval','time_interval_estimated_xy_50px']}
 for rec in read(EXP/'prepared/labels.json')['segments']:
  vid=rec['video_id'];sid=rec['segment_id'];meta=metadata[sid];off=meta['canonical_offset'];groups,excluded=clusters(rec['events'],rec['unknown_frames']);usable=[e for g in groups for e in g['events']];ids={e['event_id'] for e in usable};ignore=set(rec['unknown_frames'])
  for e in rec['events']:
   if e['event_id'] not in ids:ignore.update(e['canonical_frames'])
  bad={e['event_id'] for e in rec['excluded_events']}
  for e in full[vid]['events']:
   if e['event_id'] in bad:ignore.update(f-off for f in e['canonical_frames'] if 0<=f-off<meta['frames'])
  lookup={e['event_id']:e for e in raw[vid]['events']};events=[]
  for e in usable:
   if e['kind']!='landing':continue
   point=lookup[e['event_id']].get('position') or {};x=point.get('x_estimate');y=point.get('y_estimate');xy=None
   if isinstance(x,(int,float)) and isinstance(y,(int,float)) and math.isfinite(x) and math.isfinite(y):xy=[x*1920/raw[vid]['frame_width'],y*1080/raw[vid]['frame_height']]
   events.append(dict(frames=e['frames'],xy=xy))
  for mode in totals:totals[mode][rec['role']].update(match(events,predictions[sid],ignore,mode!='time_interval'))
 result=dict(protocol=protocol,metrics={})
 for mode,roles in totals.items():
  combined=Counter()
  for q in roles.values():combined.update(q)
  roles['combined']=combined
  for q in roles.values():
   tp,fp,fn=q['tp'],q['fp'],q['fn'];q['precision']=tp/(tp+fp) if tp+fp else 0;q['recall']=tp/(tp+fn) if tp+fn else 0;q['f1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
  result['metrics'][mode]=roles
 save(EXP/'analysis/existing_labels_f1.json',result);print(json.dumps(result['metrics'],ensure_ascii=False))
if __name__=='__main__':main()
