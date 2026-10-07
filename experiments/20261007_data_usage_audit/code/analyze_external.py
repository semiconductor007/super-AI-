"""Verify downloaded raw evidence and analyze the frozen external run without GPU."""
import argparse, hashlib, importlib.util, json, math, tarfile
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--history-root',type=Path,required=True)
    ap.add_argument('--archive',type=Path,required=True)
    a=ap.parse_args()
    receipt=read(EXP/'analysis/external_result_receipt.json')
    assert sha(a.archive)==receipt['archive_sha256']
    with tarfile.open(a.archive) as t:
        assert set(t.getnames())==set(receipt['files'])
        for m in t.getmembers():
            target=(a.root/m.name).resolve()
            assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
            assert target.is_relative_to((a.root/'experiments/20261007_data_usage_audit').resolve())
            raw=t.extractfile(m).read()
            assert hashlib.sha256(raw).hexdigest()==receipt['files'][m.name]['sha256']
            if target.exists(): assert target.read_bytes()==raw, 'Refuse overwrite differing local evidence'
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(raw)
    run=EXP/'runs/external_v1'
    comparison=read(run/'comparison.json')
    assert sha(run/'comparison.json')==receipt['run_status']['comparison_sha256']
    assert read(run/'identity.json')['plan_sha256']==sha(EXP/'external_plan.json')
    scorer_path=a.history_root/'experiments/blurball_20260929/code/scoring/score.py'
    assert sha(scorer_path)==read(EXP/'external_plan.json')['fixed_base_source_hashes']['experiments/blurball_20260929/code/scoring/score.py']
    spec=importlib.util.spec_from_file_location('scorer',scorer_path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    data=a.root/'datasets/openttgames/test_2/prepared25_v1'
    gt=[json.loads(s) for s in (data/'landings.jsonl').read_text().splitlines()]
    lineages=read(data/'gt_lineage.json')
    results={}
    for name in ['control','candidate']:
        p=[dict(json.loads(s),_line=i+1) for i,s in enumerate((run/name/'predictions.jsonl').read_text().splitlines())]
        result=scorer.score_events(p,gt)
        assert result==comparison['results'][name]['primary_supplied_gt_spatiotemporal']
        matched={v['gt_line'] for v in result['matches']}
        per_gt=[]
        for i,g in enumerate(gt,1):
            near=[dict(prediction_line=k+1,frame_id=r['frame_id'],position_error_px=math.hypot(r['x']-g['x'],r['y']-g['y']))
                  for k,r in enumerate(p) if abs(r['frame_id']-g['frame_id'])<=1]
            per_gt.append(dict(gt_line=i,frame_id=g['frame_id'],native_frame_id=lineages[i-1]['native_frame_id'],
                               spatially_matched=i in matched,near_time_predictions=near))
        results[name]=dict(metrics={k:result[k] for k in ['tp','fp','fn','f1','precision','recall']},per_gt=per_gt,
                           infer_fps=comparison['results'][name]['performance']['infer_fps'])
    old={r['gt_line'] for r in results['control']['per_gt'] if r['spatially_matched']}
    new={r['gt_line'] for r in results['candidate']['per_gt'] if r['spatially_matched']}
    findings=dict(results=results,gained_gt_lines=sorted(new-old),lost_gt_lines=sorted(old-new),
                  primary_f1_percentage_point_difference=comparison['primary_f1_difference']*100,
                  provided_gt_not_official_score=True,production_adopted=False,
                  conclusions=['Net +1 spatial/time match in one external clip is weak evidence, not a final adoption gate.',
                               'Both time-only counts are 26 TP/16 FP/2 FN; adding spatial condition reduces primary TP to17/18.',
                               'The spatial gap includes GT timestamp/coordinate convention and resampling effects, not solely detector error.',
                               'Freeze rules; assess broader independent sources before adoption.'],
                  verified_files=len(receipt['files']),training_runs=0,inference_runs=2)
    dump(EXP/'analysis/external_findings.json',findings)
    dump(EXP/'analysis/external_comparison.json',comparison)
    receipt['local_verification']='All35 files match server receipt; frozen plan identity and local rescoring agree'
    dump(EXP/'analysis/external_result_receipt.json',receipt)
    print(json.dumps({k:v for k,v in findings.items() if k!='results'},indent=2))
if __name__=='__main__':main()
