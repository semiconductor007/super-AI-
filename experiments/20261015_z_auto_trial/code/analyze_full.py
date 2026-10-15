"""Audit completed full runs and report same-flow rule effects, no inference."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
from frozen_scorer import evaluate,load_events,score_events,ANGLES,prf

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def strip(p):return {k:p[k] for k in ['frame_id','x','y']}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',default='full_v001');a=ap.parse_args()
 e=a.workspace/'experiments/20261015_z_auto_trial';r=e/'runs'/a.run_id;data=a.workspace/'participant/pingpang/public_data';videos=read(data/'manifest.json')['videos'];by_id={v['video_id']:v for v in videos};gt=load_events(data/'gt_public.jsonl',by_id,ground_truth=True)
 identity=read(r/'received_identity.json')
 for rel,digest in identity['files'].items():assert hashlib.sha256((e/rel).read_bytes()).hexdigest()==digest,rel
 state=read(r/'batch_status.json');assert state['status']=='ok' and state['full_inference_runs_completed']==3
 outputs={};scores={};checks=[];counter={k:{} for k in ['current2d_shadow','pure_z','fusion']}
 for arm in ['Current2D','AutoZ','Fusion']:
  status=read(r/arm/'run_status.json');assert status['status']=='ok' and len(status['videos'])==15 and sum(v['frames'] for v in status['videos'])==2109 and all(v['status']=='ok' for v in status['videos'])
  assert status['validation']['n_errors']==0
  score=evaluate(data/'manifest.json',data/'gt_public.jsonl',r/arm/'predictions.jsonl',r/arm/'run_status.json');stored=read(r/arm/'score.json');assert score['scores']==stored['scores'] and score['aggregate_event_metrics']==stored['aggregate_event_metrics']
  scores[arm]=dict(scores=score['scores'],aggregate=score['aggregate_event_metrics'],per_angle=score['per_angle'],performance=score['performance'],warnings=score['warnings'])
  outputs[arm]=load_events(r/arm/'predictions.jsonl',by_id)
 for v in videos:
  vid=v['video_id'];d=read(r/'Fusion/diagnostics'/f'{vid}_events.json');z=d['automatic_z'];control=[strip(p) for p in outputs['Current2D'][vid]];fused=[strip(p) for p in outputs['Fusion'][vid]]
  assert fused==z['fused'] and all(p in fused for p in z['events'])
  # Frozen policy replay on the actual fusion ball stream.
  replay=[dict(p) for p in z['events']]
  for p in sorted(z['current_2d'],key=lambda p:p['frame_id']):
   if all(abs(p['frame_id']-q['frame_id'])>=10 for q in replay):replay.append(dict(p))
  assert sorted(replay,key=lambda p:p['frame_id'])==fused
  counter['current2d_shadow'][vid]=z['current_2d'];counter['pure_z'][vid]=z['events'];counter['fusion'][vid]=fused
  checks.append(dict(video_id=vid,independent_current2d_exact=control==z['current_2d'],independent_pure_z_exact=[strip(p) for p in outputs['AutoZ'][vid]]==z['events'],reference_frame=z['reference_frame'],reference_status=z['status'],inferred_windows=z.get('inferred_windows',0),accepted_registration_frames=z.get('accepted_registration_frames',0)))
 def counter_score(predictions):
  rows={v['video_id']:score_events(predictions[v['video_id']],gt[v['video_id']]) for v in videos};angles=[]
  for angle in ANGLES:
   subset=[rows[v['video_id']] for v in videos if v['angle']==angle];x={k:sum(t[k] for t in subset) for k in ['tp','fp','fn']};x.update(prf(**x));x.update(angle=angle,accuracy_points=25*x['f1']);angles.append(x)
  totals={k:sum(t[k] for t in rows.values()) for k in ['tp','fp','fn']};return dict(accuracy_out_of_75=sum(x['accuracy_points'] for x in angles),**totals,per_angle=angles)
 same={k:counter_score(v) for k,v in counter.items()};delta=same['fusion']['accuracy_out_of_75']-same['current2d_shadow']['accuracy_out_of_75']
 result=dict(scope='Public development complete inference; not independent or hidden validation',run_id=a.run_id,full_runs=scores,same_fusion_detection_stream_accuracy_only=same,same_stream_accuracy_delta=delta,video_checks=checks,all_independent_current2d_exact=all(x['independent_current2d_exact'] for x in checks),all_independent_pure_z_exact=all(x['independent_pure_z_exact'] for x in checks),inferred_windows=sum(x['inferred_windows'] for x in checks),runtime_source_manifest_sha256=identity['source_manifest_sha256'],training_runs=0,full_inference_runs=3)
 output=e/'analysis'/f'{a.run_id}_verification.json';assert not output.exists();output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(scores={k:v['scores'] for k,v in scores.items()},same_stream=same,checks=result['video_checks']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
