"""Verify actual candidate lifecycle against the existing frozen gap-only ablation."""
import argparse,hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():ap.error('new output required')
 exp=Path(__file__).resolve().parents[1];v=exp/'versions/v001';task=v/'participant/pingpang'
 lock=read(v/'source_manifest.json')
 for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
 for entry in read(v/'official_sources.json')['small_files']:assert sha(v/entry['path'])==entry['sha256'],entry['path']
 parent=a.workspace/'experiments/20261014_combo_conflict_selection';run=parent/'runs/full_v001'
 for rel,h in read(run/'received_identity.json').items():assert sha(run/rel)==h,rel
 original_release=parent/'versions/v001/participant/pingpang/participant/e05_local_v001/release.py';source=original_release.read_text(encoding='utf-8');needle="if all(t['passed'] for t in turns):";assert source.count(needle)==1
 reference={};exec(compile(source.replace(needle,"if all(t['passed'] for t in turns) and not close:"),str(original_release)+'#frozen_gap_reference','exec'),reference)
 sys.path.insert(0,str(task))
 from participant.e05_gap_v001.solution import Solution,RecordingDetector
 from participant.e06_v001.prior import select
 from core.types import VideoMeta
 sol=Solution();rows=[]
 for entry in read(task/'public_data/manifest.json')['videos']:
  vid=entry['video_id'];d=read(run/'Release_v001/diagnostics'/f'{vid}_events.json');raw=d['raw_detections'];obs=[]
  for row in raw:
   if row['center_is_padding']:continue
   fid=row['observed_frame_id'];det=row['detection'];p=dict(frame_id=fid,timestamp_sec=fid/entry['fps'],visible=det is not None and det['conf']>=.75)
   if p['visible']:p.update(x=det['x'],y=det['y'],confidence=det['conf'])
   obs.append(p)
  expected,reference_decisions=reference['release'](d['combo_final_original'],d['e03']['candidates'],obs,lambda p:bool(select([p],d['e06']['prior'],sol.config)[0]))
  class Detector:
   def reset(self):self.i=0
   def detect(self,*args):x=raw[self.i]['detection'];self.i+=1;return x
  class Table:
   def locate(self,*args):return None,dict(observations=d['e06']['prior']['observations'])
  sol.det=RecordingDetector(Detector());sol.locator=Table();sol.output=None;vm=VideoMeta.from_entry(entry);sol.reset(vm)
  for f in range(vm.n_frames):sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
  actual=[p.to_dict() for p in sol.finish_video(vm)]
  assert actual==expected,vid
  assert sol.event_diagnostics['combo_final_original']==d['combo_final_original'],vid
  assert sol.det.rows==raw and sol.det.original.i==vm.n_frames,vid
  assert sol.finish_video(vm)==[],vid
  added=sol.event_diagnostics['local_release']['additions'];baseline=d['combo_final_original']
  for point in added:
   assert all(abs(point['frame_id']-p['frame_id'])>=10 for p in baseline+added if p is not point),vid
  rows.append(dict(video_id=vid,frames=vm.n_frames,gap_reference_outputs_exact=True,combo_original_exact=True,additions=added,repeat_finish_empty=True))
 audit_path=a.workspace/'experiments/20261014_release_evidence_audit/analysis/audit.json';audit=read(audit_path)
 result=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),status='ok',videos=rows,frames=sum(x['frames'] for x in rows),official_files_verified=49,frozen_source_files_verified=len(lock['sources']),source_manifest_sha256=sha(v/'source_manifest.json'),reference_release_sha256=sha(original_release),reference_audit_sha256=sha(audit_path),cached_reference_score=audit['per_arm']['gap_only'],new_GT_scoring_runs=0,training_runs=0,model_forward_runs=0,full_inference_runs=0,FPS=None,real_prepare_not_executed=True,training_154_file_read=False,limits=['Existing public-development data; score is previously recorded ablation, not new confirmation','No GPU prepare or full speed measurement','Mechanism plausibility does not certify hidden performance'])
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:x for k,x in result.items() if k!='videos'}))
if __name__=='__main__':main()
