"""Seal a completed/failed finite batch, retain large raw diagnostics on server."""
import argparse,json,os,subprocess,tarfile
from pathlib import Path
from common import ROOT,EXP,read,dump,sha,now,check_lock

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args()
    batch=EXP/'runs'/a.run;state=read(batch/'run_status.json')
    if state['status']=='running' or state.get('active_pid'):raise RuntimeError('Do not archive an active batch')
    check_lock();out=EXP/'analysis'/(a.run+'_collection');out.mkdir(exist_ok=False)
    commands=[['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],['ps','-eo','pid,ppid,comm,etimes']]
    post=[]
    for args in commands:
        r=subprocess.run(args,capture_output=True,text=True);post.append(dict(args=args,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    dump(out/'postflight.json',dict(checked_at=now(),batch_state=state,checks=post))
    files=[]
    extra=EXP/'runs/pilot_extra_seeds_v001'
    if extra.exists() and read(extra/'run_status.json')['status']=='running':raise RuntimeError('Extra seeds still running')
    for top in [batch,EXP/'runs'/(a.run+'_pilot'),extra]+sorted((EXP/'runs').glob(a.run+'_seed*')):
        if top.exists():files.extend(p for p in top.rglob('*') if p.is_file())
    contracts=EXP/'runs'/(a.run+'_contracts')
    for name in ('run_status.json','exit_code.txt'):
        p=contracts/name
        if p.exists():files.append(p)
    features=EXP/'runs'/(a.run+'_features')
    for name in ('index.json','identity.json','run_status.json','exit_code.txt','predictions.jsonl'):
        p=features/name
        if p.exists():files.append(p)
    if (features/'features').exists():files.extend((features/'features').glob('*.npz'))
    for top in (EXP/'logs',EXP/'analysis/server_sync_v001'):
        if top.exists():files.extend(p for p in top.glob('*') if p.is_file() and p.name!='previous_STATUS.md')
    diagnostic_files=[p for p in (features/'diagnostics').glob('*') if p.is_file()]
    dump(out/'retained_server_diagnostics.json',dict(scope='Raw parent diagnostic files retained on server, not included in transfer archive',
        files={p.relative_to(EXP).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in diagnostic_files}))
    dump(out/'included_manifest.json',dict(files={p.relative_to(EXP).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(set(files))}))
    files.extend(out.glob('*.json'));dest=EXP/'delivery';dest.mkdir(exist_ok=True);archive=dest/(a.run+'_results.tar.gz')
    if archive.exists():raise FileExistsError(archive)
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(set(files)):tar.add(p,arcname=p.relative_to(EXP).as_posix())
    receipt=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),batch_status=state['status'],created_at=now())
    dump(dest/(a.run+'_results_receipt.json'),receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
