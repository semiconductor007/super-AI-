"""Full inference for the isolated guard. No incomplete-GT full-video score."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from compare_cached import ROOT, EXP, read, verify_scope, w

def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',required=True); a=ap.parse_args()
    if not a.run.replace('_','').isalnum(): raise ValueError('Invalid run identifier')
    run=EXP/'runs'/a.run; run.mkdir(parents=True,exist_ok=False)
    start=now(); timer=time.perf_counter(); commands=[]; completed=0
    plan=read(EXP/'gpu_protocol.json'); official=ROOT/'participant'
    env=dict(os.environ)
    for key in ('SOLUTION','TABLE_CONTACT_MODE','BLURBALL_BOUNCE_MODE','OFFICIAL_FOUNDATION_CACHE'):
        env.pop(key,None)
    def frozen():
        for rel,want in {**plan['source_hashes'],**plan['actual_server_input_hashes']}.items():
            if w.gate.sha(ROOT/rel)!=want: raise ValueError('Frozen source/input changed: '+rel)
    def execute(name, argv, execution_env=env):
        dump(run/'run_status.json',dict(status='running',stage=name,pid=os.getpid(),started_at=start))
        with (run/(name+'.log')).open('w') as log:
            p=subprocess.Popen(argv,cwd=official,env=execution_env,stdout=log,stderr=subprocess.STDOUT)
            dump(run/'active_child.json',dict(pid=p.pid,argv=argv,cwd=str(official),stage=name))
            rc=p.wait()
        (run/(name+'.rc')).write_text(str(rc)+'\n')
        commands.append(dict(stage=name,argv=argv,exit_code=rc)); dump(run/'commands.json',commands)
        if rc: raise RuntimeError(name+' failed; output retained')
    try:
        frozen()
        meta,rows,full_meta=verify_scope(read(EXP/'analysis/five_window_contract.json'))
        scorer=w.load_scorer(ROOT)
        gt=w.gate.load_external_gt(ROOT/read(EXP/'analysis/five_window_contract.json')['ground_truth']['path'],meta,scorer,False)
        execute('gpu_inventory',['nvidia-smi','-L'])
        for task in ('pingpang','basketball'):
            execute(task+'_integrity',[sys.executable,task+'/integrity.py','--verify'])
            execute(task+'_environment',[sys.executable,task+'/scripts/check_env.py'])
        dump(run/'identity.json',dict(protocol_sha256=w.gate.sha(EXP/'gpu_protocol.json'),
            source_hashes=plan['source_hashes'],input_hashes=plan['actual_server_input_hashes'],
            git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','-C',str(ROOT),'status','--short'],text=True),started_at=start))
        reports={}
        for name in plan['execution_order']:
            arm,dataset=name.rsplit('_',1); output=run/name
            ev=dict(env,TABLE_CONTACT_MODE='independent_wrists',OFFICIAL_FOUNDATION_CACHE=str(run/'trt_cache'))
            execute(name,[sys.executable,'pingpang/run.py','--input',str(ROOT/plan[dataset+'_input']),
                '--output',str(output),'--solution',plan['solutions'][arm],'--decoder','gpu','--timeout-sec','7200'],ev)
            status=read(output/'run_status.json'); manifest=read(ROOT/plan[dataset+'_input']/'manifest.json')['videos']
            totals=status['totals']
            if not(status['status']=='ok' and totals['ok']==len(manifest) and totals['frames']==sum(v['n_frames'] for v in manifest)
                and not(totals['failed'] or totals['skipped'] or totals['cpu_fallback'] or status['validation']['n_errors'])):
                raise RuntimeError('Incomplete/invalid full inference: '+name)
            completed+=1
            if dataset=='external':
                pred=scorer.load_events(output/'predictions.jsonl',full_meta)
                by_video={vid:w.score_window(pred[vid],gt[vid],rows[vid],scorer) for vid in meta}
                report=dict(by_video=by_video,pooled=scorer.prf(*[sum(r[k] for r in by_video.values()) for k in ('tp','fp','fn')]),
                    metric='covered_window_f1',seconds=100,whole_video_F1=None,full_six_window_F1=None,
                    contract_sha256=w.gate.sha(EXP/'analysis/five_window_contract.json'),
                    performance=status['performance'],timing=status['timing'],official_score=False,unseen_test=False)
            else:
                report=scorer.evaluate(ROOT/plan['public_input']/'manifest.json',ROOT/plan['public_input']/'gt_public.jsonl',
                    output/'predictions.jsonl',output/'run_status.json')
            report['predictions_sha256']=w.gate.sha(output/'predictions.jsonl')
            dump(output/'local_metrics.json',report); reports[name]=report
        frozen()
        dump(run/'comparison.json',dict(reports=reports,production_adopted=False,training_runs=0,
            inference_runs=completed,caveat='Development diagnostics; candidate chosen after inspecting these scenes. No unseen-test claim.'))
        dump(run/'run_status.json',dict(status='ok',exit_code=0,started_at=start,finished_at=now(),
            elapsed_seconds=time.perf_counter()-timer,inference_runs=completed,training_runs=0))
    except Exception as e:
        dump(run/'run_status.json',dict(status='failed',exit_code=1,error=repr(e),started_at=start,finished_at=now(),inference_runs=completed))
        raise

if __name__=='__main__': main()
