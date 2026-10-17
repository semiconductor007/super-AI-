"""Prepared finite GPU regression. Leaves the active official /participant unchanged.

After server AGENTS/STATUS, activity, both integrity/environment checks, extract
the verified candidate under /opt, then compare old/fixed V002 in separate
processes with the SAME cached TensorRT engine. No GT scoring or submission.
"""
import datetime,hashlib,json,os,shutil,subprocess,zipfile
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_fps_compatibility_fix')
OUT=EXP/'runs/full_v001';PY='/opt/conda/envs/conda_env/bin/python3'
PARENT=Path('/opt/gap_v002_20261016/participant_before_official_diag_v001')
TARGET=Path('/opt/gap_v002_fps_compat_v001_20261017')
CACHE=Path('/mnt/storage/experiments/20261017_official_submission_diagnostic/runs/acceptance_v001/joint/pingpang/trt_cache')
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    OUT.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now(),pid=os.getpid(),completed=[])
    env=os.environ.copy();env.pop('SOLUTION',None);env.pop('DECODER',None)
    env['PATH']='/opt/conda/envs/conda_env/bin:'+env.get('PATH','/usr/bin:/bin')
    env['LD_LIBRARY_PATH']='/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    def run(label,args):
        dump(OUT/(label+'_command.json'),dict(args=args,cwd='/participant'))
        with (OUT/(label+'.log')).open('x') as log:
            p=subprocess.Popen(args,cwd='/participant',env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(stage=label,active_pid=p.pid);dump(OUT/'run_status.json',state);rc=p.wait()
        (OUT/(label+'.exit_code.txt')).write_text(str(rc)+'\n');assert rc==0,(label,rc)
        state['completed'].append(label);state['active_pid']=None;dump(OUT/'run_status.json',state)
    try:
        assert PARENT.is_dir() and CACHE.is_dir() and not TARGET.exists()
        for task in ('pingpang','basketball'):
            run(task+'_integrity',[PY,f'/participant/{task}/integrity.py','--verify'])
            run(task+'_environment',[PY,f'/participant/{task}/scripts/check_env.py'])
        receipt=json.loads((EXP/'analysis/package_receipt.json').read_text())
        archive=EXP/'delivery/gap_v002_fps_compat_v001_20261017.zip'
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if item.is_dir():continue
                p=Path('/opt')/item.filename;assert p.resolve().is_relative_to(TARGET) and not p.exists()
                p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(item))
                p.chmod(0o755 if p.suffix=='.sh' else 0o644)
        run('candidate_package',[PY,str(TARGET/'verify_package.py')])
        oldfiles=json.loads((Path('/opt/gap_v002_20261016')/'PACKAGE_MANIFEST.json').read_text())['files']
        changed=[]
        for rel,row in oldfiles.items():
            if not rel.startswith('participant/'):continue
            before=PARENT/Path(rel).relative_to('participant');after=TARGET/rel
            assert hashlib.sha256(before.read_bytes()).hexdigest()==row['sha256']
            if before.read_bytes()!=after.read_bytes():changed.append(rel)
        assert changed==['participant/pingpang/participant/e06_v001/solution.py']
        source=Path('/participant/input/pingpang').resolve();manifest=json.loads((source/'manifest.json').read_text())
        fraction=OUT/'fractional_manifest_input';fraction.mkdir()
        entry=dict(manifest['videos'][0]);entry['fps']=24.999;entry['path']=str((source/entry['path']).resolve())
        dump(fraction/'manifest.json',dict(videos=[entry]))
        sequence=[('parent_A',PARENT,source),('candidate_A',TARGET/'participant',source),
                  ('candidate_B',TARGET/'participant',source),('parent_B',PARENT,source),
                  ('candidate_fractional',TARGET/'participant',fraction)]
        statuses={};predictions={}
        for label,project,inputs in sequence:
            target=OUT/label;target.mkdir();shutil.copytree(CACHE,target/'trt_cache')
            run(label,[PY,str(project/'pingpang/run.py'),'--input',str(inputs),'--output',str(target),'--solution','participant.solution:Solution','--decoder','gpu'])
            s=json.loads((target/'run_status.json').read_text());assert s['status']=='ok' and not s['validation']['n_errors']
            assert all(v['status']=='ok' for v in s['videos'])
            statuses[label]=s;predictions[label]=[json.loads(x) for x in (target/'predictions.jsonl').read_text().splitlines()]
        equality={label:predictions[label]==predictions['parent_A'] for label in ('candidate_A','candidate_B','parent_B')}
        dump(OUT/'comparison.json',dict(exact_prediction_equality=equality,performance={k:s['performance'] for k,s in statuses.items()},
             fractional_case='Manifest 24.999 parsed as 24, original source video bytes/PTS unchanged; not a remuxed fractional-FPS stream',
             official_default_replaced=False,official_submission=False))
        assert all(equality.values()),'Inspect parent repeat stability and any changed prediction before claiming equivalence'
        state.update(status='ok',exit_code=0)
    except BaseException as e:state.update(status='failed',exit_code=1,error=repr(e));raise
    finally:state['finished_at']=now();dump(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
