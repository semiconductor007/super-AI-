"""Freeze the evaluation first, then prepare only the authorized 66 videos."""
import ast,hashlib,importlib.util,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
STATIC=ROOT/'experiments/20261021_static_revisit';VER=ROOT/'experiments/20261016_event_verifier'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
 assert not (EXP/'protocol.json').exists(),'Never replace a frozen evaluation protocol'
 frozen=ROOT/'experiments/20261021_evaluation_freeze/protected_videos.json';ids=read(frozen)
 protected=set(ids['protected_video_ids']);assert len(protected)==66
 split=read(VER/'analysis/split.json');others=set(split['train']);assert len(others)==88 and not protected&others
 manifest=read(STATIC/'runtime_manifest.json')
 for r in manifest['files']:assert sha(STATIC/'versions/v001/participant'/r['path'])==r['sha256'],r['path']
 # Copy only the existing pure scoring functions, preserving their semantics.
 metric='import itertools,math\nfrom collections import Counter\n'
 sources=[(VER/'code/run_pair_selection.py','coverage'),(VER/'versions/v001/participant/pingpang/participant/event_verifier_v001/interval_loss.py','clusters')]
 for p,name in sources:
  tree=ast.parse(p.read_text(encoding='utf8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
  metric+='\n'+ast.unparse(node)+'\n'
 (EXP/'code/metrics.py').write_bytes(metric.encode())
 protocol=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),authorization='User explicitly requested one evaluation of the latest candidate on the frozen 66 videos; no development authorization',candidate_entry='participant.static_revisit_v001.solution:Solution',runtime_source_commit='39a6ee006af0e54ad2c03f48fffdfe8602f18f03',runtime_manifest_sha256=sha(STATIC/'runtime_manifest.json'),runtime_files=manifest['files'],protected_list_sha256=sha(frozen),split_sha256=sha(VER/'analysis/split.json'),dataset_sha256=sha(VER/'prepared/dataset.json'),evaluation_ids=sorted(protected),arms=['static_revisit_v001','same_stream_threeclass_parent'],candidate_selection=False,threshold_changes=False,training=False,protocol='Existing 25Hz nearest-PTS canonical images, resize 1920x1080, split at unsupported sampling gaps; unchanged interval masks and maximum one-to-one event coverage',primary_metric='eligible labelled landing interval coverage; no complete FP/F1/XY/competition score',secondary_metrics=['outputs in hit-only labelled intervals','ambiguous overlap outputs','unlabelled_or_excluded outputs','output count'],scope_limit='Previously exposed groups; not a new blind test. Canonicalized fragments may reduce 3D support. No subsequent development from these results.',code_sha256={p.relative_to(EXP).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))},scoring_sources={p.relative_to(ROOT).as_posix():sha(p) for p,_ in sources})
 assert protocol['dataset_sha256']==read(VER/'protocol.json')['dataset_sha256']
 save(EXP/'protocol.json',protocol) # Written BEFORE selected label payload is parsed.
 spec=importlib.util.spec_from_file_location('select_authorized',STATIC/'code/allowed_data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 inputs=[];labels=[]
 for video in m.select_objects(VER/'prepared/dataset.json','videos',protected,others):
  metadata={k:v for k,v in video.items() if k not in ['events','unknown_frames','background_supervision','previous_detector_selection']};inputs.append(metadata)
  role='original_development' if video['video_id'] in ids['original_development'] else 'original_confirmation'
  for s,frames in enumerate(video['continuous_segments']):
   bagset=set(frames);off=frames[0];events=[];excluded=[]
   for event in video['events']:
    f=event['canonical_frames']
    if not bagset.intersection(f):continue
    if not set(f)<=bagset:excluded.append(dict(event_id=event['event_id'],reason='event_bag_crosses_missing_image_gap'));continue
    row=dict(event);row['canonical_frames']=[x-off for x in f];events.append(row)
   labels.append(dict(video_id=video['video_id'],segment_id=video['video_id']+'__s'+str(s).zfill(3),role=role,events=events,unknown_frames=[x-off for x in video['unknown_frames'] if x in bagset],excluded_events=excluded))
 assert {v['video_id'] for v in inputs}==protected
 save(EXP/'prepared/inputs.json',dict(videos=inputs))
 save(EXP/'prepared/labels.json',dict(segments=labels))
 save(EXP/'prepared/receipt.json',dict(protocol_sha256=sha(EXP/'protocol.json'),input_sha256=sha(EXP/'prepared/inputs.json'),label_sha256=sha(EXP/'prepared/labels.json'),videos=len(inputs),segments=len(labels),frames=sum(len(fs) for v in inputs for fs in v['continuous_segments']),non_evaluation_label_objects_loaded=0))
 print(json.dumps(read(EXP/'prepared/receipt.json')))
if __name__=='__main__':main()
