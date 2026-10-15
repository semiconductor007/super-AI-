"""v005/v006 full-run acceptance: actual decisions and outputs must agree."""
import argparse,hashlib,json,statistics
from pathlib import Path
from frozen_scorer import evaluate

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_bytes((json.dumps(v,indent=2)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def project(rows,keys):return [{k:r[k] for k in keys if k in r} for r in rows]
def ref_decisions(z):return [dict(frame_id=r['frame_id'],visibility=r['visibility'],usable=r['geometry']['usable'],reason=r['geometry']['reason']) for r in z['reference_review']]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args();e=a.workspace/'experiments/20261015_z_auto_trial';run=e/'runs'/a.run_id;state=read(run/'batch_status.json');assert state['full_inference_runs_completed']==4
 for version,h in state['source_manifests'].items():
  v=e/'versions'/version;assert sha(v/'source_manifest.json')==h
  for p,h in read(v/'source_manifest.json')['sources'].items():assert sha(v/p)==h,p
 same_heat=read(run/'same_heat_check.json');assert same_heat['status']=='ok' and len(same_heat['samples'])==47;assert read(run/'cpu_registration_check.json')['status']=='ok'
 result=dict(scope='Complete public-development speed comparison, not hidden generalization',training_runs=0,full_inference_runs=4,scores={},timings={},comparisons={},all_checks_passed=True,finish_workers=state['finish_workers'],same_heat_samples=47)
 predictions={n:lines(run/n/'predictions.jsonl') for n in ['Old_A','New_A','New_B','Old_B']};data=a.workspace/'participant/pingpang/public_data'
 for name in predictions:
  s=read(run/name/'run_status.json');assert s['status']=='ok' and s['totals']['frames']==2109 and len(s['videos'])==15 and s['validation']['n_errors']==0
  assert all(x['status']=='ok' for x in s['videos']);score=evaluate(data/'manifest.json',data/'gt_public.jsonl',run/name/'predictions.jsonl',run/name/'run_status.json');assert score['scores']==read(run/name/'score.json')['scores'];result['scores'][name]=score['scores'];result['timings'][name]=dict(timing=s['timing'],performance=s['performance'])
 for name in ['New_A','New_B','Old_B']:
  rows=[];passed=predictions[name]==predictions['Old_A']
  for p in sorted((run/'Old_A/diagnostics').glob('*_events.json')):
   old=read(p);new=read(run/name/'diagnostics'/p.name);x,y=old['automatic_z'],new['automatic_z']
   checks=dict(raw_exact=old['raw_detections']==new['raw_detections'],reference_decisions_exact=ref_decisions(x)==ref_decisions(y) and x['reference_frame']==y['reference_frame'],parent_exact=x['current_2d']==y['current_2d'],registration_decisions_exact=project(x['registration'],['frame_id','status','reason','gates'])==project(y['registration'],['frame_id','status','reason','gates']),window_decisions_exact=project(x['windows'],['center','frames','status','center_is_valley'])==project(y['windows'],['center','frames','status','center_is_valley']),candidate_decisions_exact=project(x['candidates'],['frame_id','x','y','height_pass','xy_pass'])==project(y['candidates'],['frame_id','x','y','height_pass','xy_pass']),z_events_exact=x['events']==y['events'],fused_exact=x['fused']==y['fused'])
   differences=[];skipped=0;honest=True
   for before,after in zip(x['reference_review'],y['reference_review']):
    ids=after.get('decode',{}).get('decoded_point_ids',list(range(13)));missing=[i for i in range(13) if i not in ids];skipped+=len(missing)
    if missing:
     honest=honest and ids==[0,1,4,5] and after['geometry']['reason'] in ['four_confident_in_image_corners_unavailable','degenerate_or_crossed_corners'] and not after['geometry']['usable'] and all(after['keypoints_xy'][i] is None for i in missing)
    if after['geometry']['usable']:honest=honest and ids==list(range(13))
    for i in ids:
     for d in range(2):differences.append(abs(before['keypoints_xy'][i][d]-after['keypoints_xy'][i][d]))
   checks['skipped_coordinates_honestly_unused']=honest
   if name.startswith('New'):
    s=y['streaming'];checks['bounded_and_joined']=s.get('maximum_pending',0)<=2*state['finish_workers'] and s.get('maximum_live_threads',0)<=state['finish_workers'] and s.get('streaming_maximum_pending',0)<=16 and s.get('streaming_maximum_live_threads',0)<=8 and s.get('worker_threads_joined',True)
   passed=passed and all(checks.values());rows.append(dict(video_id=p.stem.replace('_events',''),checks=checks,skipped_unused_coordinates=skipped,independent_forward_max_computed_coordinate_delta_px=max(differences or [0.]),registration_floats_exact=x['registration']==y['registration'],window_floats_exact=x['windows']==y['windows']))
  assert len(rows)==15;result['comparisons'][name]=dict(all_decisions_and_predictions_exact=passed,videos=rows);result['all_checks_passed']=result['all_checks_passed'] and passed
 old=[result['timings'][n]['timing']['infer_sec'] for n in ['Old_A','Old_B']];new=[result['timings'][n]['timing']['infer_sec'] for n in ['New_A','New_B']]
 result['speed']=dict(old_seconds=old,new_seconds=new,median_seconds_saved=statistics.median(old)-statistics.median(new),both_new_faster=max(new)<min(old),confidence='Two repeats only; no confidence interval')
 result['decision']='Keep v005 and inspect differences' if not result['all_checks_passed'] else ('Faster v006 candidate; no default change' if result['speed']['both_new_faster'] else 'No unambiguous gain; keep v005')
 dump(run/'verified_comparison.json',result);print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},indent=2))
 if not result['all_checks_passed']:raise SystemExit(2)

if __name__=='__main__':main()
