"""Hash-verified paired full-run scoring and same-run B0 preservation audit."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def key(p):return p['video_id'],p['frame_id'],p['x'],p['y']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
 run=EXP/'runs'/a.run_id;receipt=load(run/'received_identity.json')
 for rel,h in receipt.items():assert sha(run/rel)==h,rel
 assert load(run/'batch_status.json')['status']=='ok'
 scorer=a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
 assert sha(scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
 spec=importlib.util.spec_from_file_location('score',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
 public=EXP/'versions/v001/participant/pingpang/public_data';manifest=load(public/'manifest.json')['videos']
 reports={};preds={}
 for arm in ('B0','E06_v001','Combo_v001'):
  p=run/arm/'predictions.jsonl';status=run/arm/'run_status.json'
  report=sc.evaluate(public/'manifest.json',public/'gt_public.jsonl',p,status)
  dump(run/arm/'public_score.json',report);reports[arm]=report;preds[arm]=rows(p)
  assert load(status)['status']=='ok' and load(status)['validation']['n_errors']==0
 assert all(key(p) in {key(q) for q in preds['B0']} for p in preds['E06_v001'])
 additions=[];changes=[];b0_exact=[]
 for meta in manifest:
  vid=meta['video_id'];diag=load(run/'Combo_v001/diagnostics'/f'{vid}_events.json')
  e6=load(run/'E06_v001/diagnostics'/f'{vid}_events.json')
  expected=[{k:p[k] for k in ('frame_id','x','y')} for p in preds['B0'] if p['video_id']==vid]
  assert diag['baseline_events']==expected,vid
  assert [p['event'] for p in e6['decisions']]==expected,vid
  assert diag['e06']['prior']==e6['prior'],vid
  b0_exact.append(vid)
  scores={arm:next(p for p in report['per_video'] if p['video_id']==vid) for arm,report in reports.items()}
  matches={arm:{p['gt_line'] for p in score['matches']} for arm,score in scores.items()}
  retained={key(p) for p in preds['Combo_v001'] if p['video_id']==vid}
  for p in diag['additions']:additions.append(dict(video_id=vid,**p,retained=key(dict(video_id=vid,**p)) in retained))
  changes.append(dict(video_id=vid,angle=meta['angle'],gained_gt=sorted(matches['Combo_v001']-matches['E06_v001']),
                      lost_gt=sorted(matches['E06_v001']-matches['Combo_v001']),
                      E06={k:scores['E06_v001'][k] for k in ('tp','fp','fn')},Combo={k:scores['Combo_v001'][k] for k in ('tp','fp','fn')}))
 result=dict(scope='paired full inference public15 local rescore, reused development data',reports={arm:dict(aggregate=r['aggregate_event_metrics'],
     accuracy_out_of_75=r['scores']['accuracy_out_of_75'],performance_out_of_25=r['scores']['performance_out_of_25'],
     total_out_of_100=r['scores']['total_out_of_100'],performance=r['performance'],per_angle=r['per_angle'],
     timing=load(run/arm/'run_status.json')['timing']) for arm,r in reports.items()},
     delta_combo_vs_B0=reports['Combo_v001']['scores']['total_out_of_100']-reports['B0']['scores']['total_out_of_100'],
     delta_combo_vs_E06=reports['Combo_v001']['scores']['total_out_of_100']-reports['E06_v001']['scores']['total_out_of_100'],
     baseline_exact_videos=len(b0_exact),same_table_priors_videos=len(b0_exact),
     gained_gt=sum(len(p['gained_gt']) for p in changes),lost_gt=sum(len(p['lost_gt']) for p in changes),
     added_candidates=len(additions),added_retained=sum(p['retained'] for p in additions),
     training_runs=0,full_inference_runs=3,independent_validation=False,scorer_sha256=sha(scorer))
 dump(run/'full_comparison.json',result);dump(run/'full_changes.json',dict(videos=changes,additions=additions))
 print(json.dumps({k:v for k,v in result.items() if k!='reports'},ensure_ascii=False))
 for arm,r in result['reports'].items():print(arm,json.dumps({k:v for k,v in r.items() if k!='per_angle'},ensure_ascii=False))
if __name__=='__main__':main()
