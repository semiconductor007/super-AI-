"""Compare original-B0 cached public outputs with the stated public reference.

No fitting to the reference numbers; two already-declared ignore policies only.
"""
import argparse,hashlib,importlib.util,json
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 root=a.workspace
 helper=root/'experiments/20261014_release_evidence_audit/code/audit.py'
 spec=importlib.util.spec_from_file_location('recount_for_reference',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 public=root/'experiments/20261014_combo_conflict_selection/versions/v001/participant/pingpang/public_data'
 manifest=read(public/'manifest.json')['videos'];gt=rows(public/'gt_public.jsonl')
 assert sha(public/'gt_public.jsonl')=='f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'
 result={'official_reference':{'scope':'public only; rounded reference, no external guarantee','aggregate_f1':.604,'per_angle_f1':{'0度':.408,'45度':.644,'90度':.697},'document':{'path':'赛题详情.md','sha256':sha(root/'赛题详情.md')}},'saved_runs':[]}
 for label,pred in [('B0_full_v001',root/'experiments/20261013_e03_e06_combo/runs/full_v001/B0/predictions.jsonl'),('historical_after_restart',root/'official_results_after_restart/pingpang/predictions.jsonl')]:
  rr=rows(pred);out={'label':label,'prediction_sha256':sha(pred),'prediction_path':str(pred.relative_to(root)),'exact_current_source_identity':'parent experiment evidence' if label=='B0_full_v001' else 'UNKNOWN; historical context only','policies':{}}
  for ignore in (True,False):
   per={v['video_id']:m.score([p for p in rr if p['video_id']==v['video_id']],[g for g in gt if g['video_id']==v['video_id']],ignore) for v in manifest}
   agg=m.aggregate(per,manifest);c=agg['counts'];agg['aggregate_f1']=2*c['tp']/(2*c['tp']+c['fp']+c['fn'])
   out['policies']['existing_local_ignore' if ignore else 'no_ignore_sensitivity']=agg
  result['saved_runs'].append(out)
 result.update(conclusion='Neither a high nor a low B0 external score alone proves label completeness. Public reference discrepancy not fully attributed; do not alter scoring to force equality.',models_run=0,ssh_connections=0,scorer_changed=False)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
