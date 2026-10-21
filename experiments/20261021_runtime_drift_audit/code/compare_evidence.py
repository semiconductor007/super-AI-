"""Compare historical delivered public evidence with current runs; no inference."""
import hashlib,json,math,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
CURRENT=ROOT/'experiments/20261021_static_revisit'
archive=ROOT/'experiments/20261021_threeclass_candidate/received/原始服务器证据.tar.gz'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda b:hashlib.sha256(b).hexdigest()
with tarfile.open(archive) as t:
 def oldread(name):return json.load(t.extractfile(name))
 prefix='runs/full_v002_reverse/threeclass/'
 old=oldread(prefix+'run_status.json');oldscore=oldread(prefix+'score.json')
 records=[]
 def record(name,status,score):
  return dict(name=name,frames=status['totals']['frames'],timing=status['timing'],fps=status['performance']['infer_fps'],decode_sum=sum(v['decode_sec'] for v in status['videos']),solution_sum=sum(v['solution_sec'] for v in status['videos']),scores=score['scores'],per_angle=score['per_angle'])
 records.append(record('teammate_reverse',old,oldscore))
 for run in ['full_v001/baseline','full_v001/static_revisit','full_v002_reverse/static_revisit','full_v002_reverse/baseline']:
  p=CURRENT/'runs'/run;records.append(record(run,read(p/'run_status.json'),read(p/'score.json')))
 p=EXP/'runs/no_cpu_simd_baseline';records.append(record('diagnostic_no_cpu_simd',read(p/'run_status.json'),read(p/'score.json')))
 files=oldread('runtime_manifest.json')['files']
 mismatches=[r['path'] for r in files if sha((CURRENT/'versions/v001/participant'/r['path']).read_bytes())!=r['sha256']]
 rows=[]
 for p in sorted((CURRENT/'runs/full_v001/baseline/diagnostics').glob('*_events.json')):
  a=oldread(prefix+'diagnostics/'+p.name)['raw_detections'];b=read(p)['raw_detections']
  switches=crosses=0;ds=[];cs=[]
  for x,y in zip(a,b):
   x,y=x['detection'],y['detection']
   switches+=int((x is None)!=(y is None))
   if x and y:
    ds.append(math.hypot(x['x']-y['x'],x['y']-y['y']));cs.append(abs(x['conf']-y['conf']));crosses+=int((x['conf']>=.75)!=(y['conf']>=.75))
  rows.append(dict(video_id=p.stem,changed_rows=sum(x!=y for x,y in zip(a,b)),detection_presence_changes=switches,confidence_gate_crossings=crosses,max_xy_distance=max(ds,default=0),max_conf_difference=max(cs,default=0)))
 newscore=read(CURRENT/'runs/full_v001/baseline/score.json')
 events=[dict(video_id=x['video_id'],old={k:x[k] for k in ['tp','fp','fn']},current={k:y[k] for k in ['tp','fp','fn']}) for x,y in zip(oldscore['per_video'],newscore['per_video']) if any(x[k]!=y[k] for k in ['tp','fp','fn'])]
 result=dict(source_archive_sha256=sha(archive.read_bytes()),parent_files_checked=len(files),runtime_mismatches=mismatches,public_manifest_equal=oldread('public_input_manifest.json')==read(CURRENT/'public_input_manifest.json'),scorer_sha256=sha((CURRENT/'code/frozen_scorer.py').read_bytes()),timing_and_scores=records,raw_drift=rows,event_count_changes=events,historical_score_restored=False,protected_66_used=False)
(EXP/'analysis').mkdir(exist_ok=True)
(EXP/'analysis/comparison.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
print(json.dumps(dict(files=len(files),mismatches=mismatches,changed_rows=sum(r['changed_rows'] for r in rows),events=events),ensure_ascii=False))
