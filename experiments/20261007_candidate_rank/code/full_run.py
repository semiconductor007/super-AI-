"""Fixed official-flow comparison and separate proxy regression, with receipts."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    if not args.run.replace('_','').isalnum():raise ValueError('Invalid run ID')
    out=EXP/'runs'/args.run;out.mkdir(parents=True,exist_ok=False)
    started=now();timer=time.perf_counter();commands=[]
    dump(out/'run_status.json',dict(status='preflight',started_at=started,pid=os.getpid()))
    def execute(name,argv,cwd,env):
        with (out/(name+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run(argv,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        (out/(name+'.rc')).write_text(str(result.returncode)+'\n')
        commands.append(dict(name=name,argv=argv,cwd=str(cwd),solution=env.get('SOLUTION'),table_contact_mode=env.get('TABLE_CONTACT_MODE'),exit_code=result.returncode))
        dump(out/'commands.json',commands)
        if result.returncode:raise RuntimeError(name+' failed; see saved log')
    try:
        plan=read(EXP/'run_plan.json')
        for rel,value in plan['runtime_source_hashes'].items():
            if sha(ROOT/rel)!=value:raise ValueError('Planned source changed: '+rel)
        for rel,value in plan['fixed_base_source_hashes'].items():
            if sha(ROOT/rel)!=value:raise ValueError('Existing inference source changed: '+rel)
        dump(out/'identity.json',dict(run_plan_sha256=sha(EXP/'run_plan.json'),protocol_sha256=sha(EXP/'protocol.json'),
                                     actual_runtime_sources=plan['runtime_source_hashes'],frozen_base_sources=plan['fixed_base_source_hashes'],
                                     git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                                     git_status=subprocess.check_output(['git','-C',str(ROOT),'status','--short'],text=True),
                                     mode='same-session full official public comparison plus separate repeated proxy'))
        env=dict(os.environ);env.pop('SOLUTION',None);env.pop('TABLE_CONTACT_MODE',None)
        official=ROOT/'participant'
        execute('gpu_inventory',['nvidia-smi','-L'],official,env)
        for task in ['pingpang','basketball']:
            execute(task+'_integrity',[sys.executable,task+'/integrity.py','--verify'],official,env)
            execute(task+'_environment',[sys.executable,task+'/scripts/check_env.py'],official,env)
        control_env={**env,'SOLUTION':'participant.contact_lazy_v3.solution:Solution','TABLE_CONTACT_MODE':'independent_wrists'}
        execute('control_public',[sys.executable,'pingpang/run.py','--input','input/pingpang','--output',str(out/'control_pingpang'),
                                  '--solution',control_env['SOLUTION'],'--decoder','gpu','--timeout-sec','7200'],official,control_env)
        candidate_env={**env,'SOLUTION':'participant.contact_rank_v4.solution:Solution','TABLE_CONTACT_MODE':'independent_wrists'}
        execute('candidate_joint',['bash','run_all.sh','input',str(out/'candidate_joint')],official,candidate_env)
        scorer=ROOT/'experiments/blurball_20260929/code/scoring/score.py';data=official/'pingpang/public_data'
        summaries={}
        for name,path in [('control',out/'control_pingpang'),('candidate',out/'candidate_joint/pingpang')]:
            execute(name+'_score',[sys.executable,str(scorer),'--manifest',str(data/'manifest.json'),'--gt',str(data/'gt_public.jsonl'),
                                   '--predictions',str(path/'predictions.jsonl'),'--run-status',str(path/'run_status.json'),'--output',str(path/'score.json')],ROOT,env)
            status=read(path/'run_status.json');metric=read(path/'score.json')
            if status['status']!='ok' or status['validation']['n_errors']!=0:raise ValueError('Invalid full output '+name)
            summaries[name]={k:metric[k] for k in ['aggregate_event_metrics','per_angle','scores','performance']}
        basketball=read(out/'candidate_joint/basketball/run_status.json')
        if basketball['status']!='ok' or basketball['validation']['n_errors']!=0:raise ValueError('Basketball adapter self-test failed')
        execute('proxy_regression',[sys.executable,str(EXP/'code/proxy_probe.py'),'--output',str(out/'proxy_regression')],ROOT,env)
        summaries['proxy']=read(out/'proxy_regression/metrics.json')['totals']
        c=summaries['candidate'];b=summaries['control'];proxy=summaries['proxy']['confirmation_proxy']
        passes=(c['scores']['total_out_of_100']>b['scores']['total_out_of_100'] and
                c['performance']['primary_fps']>=50 and proxy['candidate']['f1']>=proxy['baseline']['f1'])
        summaries.update(decision='passes fixed diagnostic gates; independent validation remains unproven' if passes else 'retain A0; one or more fixed gates failed',
                         diagnostic_gates_passed=passes,production_adopted=False,official_leaderboard_score=False,
                         scope='Public development local recomputation and repeated agent proxy; no independent test claim')
        dump(out/'comparison.json',summaries)
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,
                                       comparison_sha256=sha(out/'comparison.json'),production_adopted=False))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=started,finished_at=now(),error=repr(exc)));raise

if __name__=='__main__':main()
