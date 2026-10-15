"""Describe observed upstream drift; does not infer a unique cause or tune rules."""
from pathlib import Path
import argparse,json,math
from frozen_scorer import load_events,score_events

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_z_auto_trial';rows=[]
 for receipt in read(e/'runs/cached_v003/result.json')['videos']:
  vid=receipt['video_id'];old=read(Path(receipt['path']));new=read(e/'runs/full_v002/Fusion/diagnostics'/f'{vid}_events.json');z=new['automatic_z'];rawold=read(w/'experiments/20261014_combo_conflict_selection/runs/full_v001/Release_v001/diagnostics'/f'{vid}_events.json')['raw_detections'];rawnew=new['raw_detections'];assert len(rawold)==len(rawnew)
  changed=0;xy_delta=[];conf_delta=[]
  for r,s in zip(rawold,rawnew):
   assert r['observed_frame_id']==s['observed_frame_id']
   p,q=r['detection'],s['detection'];changed+=p!=q
   if p and q:xy_delta.append(math.hypot(p['x']-q['x'],p['y']-q['y']));conf_delta.append(abs(p['conf']-q['conf']))
  before={r['frame_id'] for r in old['registration'] if r['status']=='accepted'};after={r['frame_id'] for r in z['registration'] if r['status']=='accepted'};of={r['frame_id'] for r in old['events']};nf={r['frame_id'] for r in z['events']}
  chosen=next((r for r in z['reference_review'] if r['geometry']['usable']),None);table_delta=None
  if chosen and old['table_supported']:
   table_delta=max(math.dist(p,q) for p,q in zip(old['table_xy_px'],chosen['keypoints_xy']))
  rows.append(dict(video_id=vid,raw_frames_changed=changed,max_raw_xy_distance= max(xy_delta,default=0),max_raw_confidence_delta=max(conf_delta,default=0),reference_same=old.get('reference_frame')==z['reference_frame'],max_table_keypoint_distance_px=table_delta,registration_before=len(before),registration_after=len(after),registration_added=len(after-before),registration_removed=len(before-after),windows_before=sum(r['status']=='inferred' for r in old['windows']),windows_after=z.get('inferred_windows',0),z_event_frames_removed=sorted(of-nf),z_event_frames_added=sorted(nf-of)))
 result=dict(comparison='Old CPU/Windows cached inputs vs actual new GPU/Linux full run',unique_cause_proven=False,observed_environment_difference='CPU to GPU; stored old ball stream to fresh TRT stream; CPU video decoder to official GPU decoder; OpenCV 4.10 to 4.11',same_rules=True,changed_raw_frame_rows=sum(r['raw_frames_changed'] for r in rows),registration_before=sum(r['registration_before'] for r in rows),registration_after=sum(r['registration_after'] for r in rows),windows_before=sum(r['windows_before'] for r in rows),windows_after=sum(r['windows_after'] for r in rows),same_reference_selection_all=all(r['reference_same'] for r in rows),videos=rows)
 manifest=read(w/'participant/pingpang/public_data/manifest.json')['videos'];by={v['video_id']:v for v in manifest};gt=load_events(w/'participant/pingpang/public_data/gt_public.jsonl',by,ground_truth=True)
 old_predictions=load_events(e/'runs/cached_v003/auto_z_then_2d_gap10/predictions.jsonl',by);new_predictions=load_events(e/'runs/full_v002/Fusion/predictions.jsonl',by);changes=[]
 for vid in by:
  before=score_events(old_predictions[vid],gt[vid]);after=score_events(new_predictions[vid],gt[vid]);old_hit={x['gt_line'] for x in before['matches']};new_hit={x['gt_line'] for x in after['matches']}
  if (before['tp'],before['fp'])!=(after['tp'],after['fp']):changes.append(dict(video_id=vid,before=[before['tp'],before['fp']],after=[after['tp'],after['fp']],lost_gt_lines=sorted(old_hit-new_hit),added_gt_lines=sorted(new_hit-old_hit)))
 result['changed_video_score_counts']=changes
 path=e/'analysis/full_vs_cached_observations.json'
 if path.exists():assert read(path)==result
 else:path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k!='videos'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
