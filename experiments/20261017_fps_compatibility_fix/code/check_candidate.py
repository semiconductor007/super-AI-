"""Reproduce original rejection and verify corrected lifecycle and protected assets."""
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def main():
    out=EXP/'runs/local_v001';out.mkdir(parents=True,exist_ok=False)
    projects={'parent':ROOT/'experiments/20261016_gap_v002_delivery/versions/v001','candidate':EXP/'versions/v001'}
    values={}
    for label,path in projects.items():
        cmd=[sys.executable,'-I',str(EXP/'code/probe_lifecycle.py'),'--project',str(path),'--output',str(out/(label+'.json'))]
        p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',timeout=90)
        (out/(label+'.stdout.log')).write_bytes(p.stdout.encode());(out/(label+'.stderr.log')).write_bytes(p.stderr.encode())
        assert p.returncode==0,(label,p.stderr)
        values[label]=json.loads((out/(label+'.json')).read_text(encoding='utf8'))
    old,new=values['parent']['cases'],values['candidate']['cases']
    assert old[0]['status']==new[0]['status']=='ok' and old[0]['events']==new[0]['events'] and old[0]['events']
    assert old[1]['runner_fps']==24 and old[1]['status']=='failed' and 'requires 25fps' in old[1]['error']
    assert all(c['status']=='ok' and c['processed']==9 for c in new)
    assert values['parent']['official_core_types_sha256']==values['candidate']['official_core_types_sha256']
    for task in ('pingpang','basketball'):
        p=subprocess.run([sys.executable,str(projects['candidate']/'participant'/task/'integrity.py'),'--verify'],capture_output=True,text=True,encoding='utf8')
        (out/(task+'_integrity.log')).write_bytes((p.stdout+p.stderr).encode());assert p.returncode==0
    manifest=json.loads((projects['parent']/'PACKAGE_MANIFEST.json').read_text(encoding='utf8'))['files']
    changed=[]
    for rel,row in manifest.items():
        if rel.startswith('participant/'):
            p=projects['candidate']/rel
            if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:changed.append(rel)
    assert changed==['participant/pingpang/participant/e06_v001/solution.py']
    result=dict(status='ok',old_rejects_runner_int_24=True,candidate_all_near_fps_cases_complete=True,
                exact_25fps_stub_predictions_unchanged=True,runtime_changed=changed,
                protected_files_and_weights_unchanged=True,model_forwards=0,server_connections=0,
                gpu_acceptance='pending',official_failure_root_cause='Not confirmed without actual failed manifest or traceback')
    (EXP/'analysis/local_checks.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(result))
if __name__=='__main__':main()
