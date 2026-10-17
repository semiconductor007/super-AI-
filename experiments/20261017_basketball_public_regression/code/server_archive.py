"""Postflight and export only this experiment; preserve other users' work."""
import argparse,datetime,hashlib,io,json,pathlib,subprocess,sys,tarfile


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(a):
    batch=a.experiment/'runs/GPU_public_L2_v2';state=json.loads((batch/'process.json').read_text())
    assert state['status']=='completed' and state['exit_code']==0 and state['completed']==6
    at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    post={'at':at,'batch_pid_live':(pathlib.Path('/proc')/str(state['pid'])).exists(),
        'GPU_compute_apps':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).splitlines(),'integrity':{}}
    frozen=json.loads((batch/'protocol.json').read_text())['hashes']
    post['frozen_files_checked']=len(frozen);post['frozen_mismatches']=[p for p,h in frozen.items() if sha(pathlib.Path(p))!=h]
    root=a.experiment.parent.parent
    for task in ['pingpang','basketball']:
        cmd=[sys.executable,str(root/'participant'/task/'integrity.py'),'--verify'];r=subprocess.run(cmd,capture_output=True,text=True)
        post['integrity'][task]={'command':cmd,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
    assert not post['batch_pid_live'] and not post['GPU_compute_apps'] and not post['frozen_mismatches']
    assert all(v['exit_code']==0 for v in post['integrity'].values())
    p=a.experiment/'postflight.json';assert not p.exists();p.write_text(json.dumps(post,ensure_ascii=False,indent=2))
    files={p.relative_to(a.experiment).as_posix():p for p in a.experiment.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.txt','.log','.py']}
    manifest=[{'path':n,'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in sorted(files.items())]
    a.output.parent.mkdir(parents=True,exist_ok=True);assert not a.output.exists()
    with tarfile.open(a.output,'w:gz') as t:
        for name,path in sorted(files.items()):t.add(path,arcname=name,recursive=False)
        raw=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8');info=tarfile.TarInfo('download_manifest.json');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    with pathlib.Path('/mnt/storage/STATUS.md').open('ab') as f:f.write(('\n\n'+at+' 篮球最终L2公开回归GPU_public_L2_v2已结束，六次完整推理/9000帧全退出0；源/输入SHA未变、两题完整性通过、当前GPU应用为空、父进程退出。正在取回证据，无后续本任务GPU计算；无队友任务可关机。初次v1前置检查失败0推理保留；模型/默认/乒乓球未改。\n').encode('utf-8'))
    print(json.dumps({'archive':str(a.output),'bytes':a.output.stat().st_size,'sha256':sha(a.output),'members':len(manifest),'postflight':post},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['experiment','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
