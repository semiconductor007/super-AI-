"""Official checks and frozen runtime identity for the bounded table probe."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    a=p.parse_args()
    output=a.experiment/'analysis/server_preflight.json'
    if output.exists():raise FileExistsError(output)
    root=Path('/mnt/storage')
    runtime=root/'experiments/20261018_runtime_opt_contact_pair/versions/runtime_v001'
    logs=a.experiment/'logs'
    logs.mkdir(exist_ok=True)
    result=dict(started_at_utc=datetime.now(timezone.utc).isoformat(),checks=[],status='running')
    try:
        agents=root/'AGENTS.md'
        result['agents_actual_present']=agents.is_file()
        if agents.is_file():
            (a.experiment/'analysis/AGENTS_read_snapshot.md').write_bytes(agents.read_bytes())
        else:
            q=subprocess.run(['git','-C',str(root),'show','HEAD:AGENTS.md'],capture_output=True)
            assert q.returncode==0
            (a.experiment/'analysis/AGENTS_git_snapshot.md').write_bytes(q.stdout)
        result['server_git_head']=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        result['shared_status_sha256_before']=hashlib.sha256((root/'STATUS.md').read_bytes()).hexdigest()
        result['git_status_before']=subprocess.check_output(['git','-C',str(root),'status','--short'],text=True)
        checks=[('gpu_list','nvidia-smi -L'),
                ('gpu_processes','nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader'),
                ('shared_pingpang_integrity','python pingpang/integrity.py --verify'),
                ('shared_basketball_integrity','python basketball/integrity.py --verify'),
                ('pingpang_environment','python pingpang/scripts/check_env.py'),
                ('basketball_environment','python basketball/scripts/check_env.py'),
                ('runtime_pingpang_integrity',f'python {runtime}/participant/pingpang/integrity.py --verify'),
                ('runtime_basketball_integrity',f'python {runtime}/participant/basketball/integrity.py --verify')]
        for name,command in checks:
            cmd='set -e\nsource /mnt/storage/competition_setup/env.sh\ncd /mnt/storage/participant\n'+command
            q=subprocess.run(['/bin/bash','-c',cmd],capture_output=True,text=True,timeout=90)
            (logs/(name+'.log')).write_text(q.stdout+q.stderr,encoding='utf-8')
            result['checks'].append(dict(name=name,command=command,exit_code=q.returncode))
            assert q.returncode==0,(name,q.returncode)
            if name=='gpu_processes':assert not q.stdout.strip(),'GPU already in use'
        manifest=json.loads((a.experiment/'analysis/expected_runtime_manifest.json').read_text())['files']
        for name,expected in manifest.items():
            assert hashlib.sha256((runtime/name).read_bytes()).hexdigest()==expected,name
        result['frozen_runtime_files_checked']=len(manifest)
        result['runtime_root']=str(runtime)
        result['status']='passed'
    except BaseException as error:
        result['status']='failed'
        result['error']=repr(error)
        raise
    finally:
        result['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k!='git_status_before'},ensure_ascii=False))


if __name__=='__main__':main()
