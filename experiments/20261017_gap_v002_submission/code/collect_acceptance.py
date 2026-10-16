"""Seal completed official acceptance, exact delivery identity and local public score."""
import json,hashlib,subprocess,tarfile,sys
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    run=EXP/'runs/acceptance_v001';state=json.loads((run/'run_status.json').read_text())
    assert state['status']=='ok' and state['exit_code']==0 and state.get('active_pid') is None
    alignment=EXP/'runs/speed_alignment_v001/run_status.json'
    if alignment.exists():
        aligned=json.loads(alignment.read_text())
        assert aligned['status'] in ('ok','failed') and aligned.get('active_pid') is None
    for name in ('joint_recheck_v001','joint_recheck_v002'):
        recheck=EXP/'runs'/name/'run_status.json'
        if recheck.exists():assert json.loads(recheck.read_text())['status']=='ok'
    out=EXP/'analysis/acceptance_collection_v001';out.mkdir(exist_ok=False)
    wrapper=Path('/opt/gap_v002_20261016');manifest=json.loads((wrapper/'PACKAGE_MANIFEST.json').read_text())['files']
    for name,value in manifest.items():
        p=Path('/participant')/Path(name).relative_to('participant') if name.startswith('participant/') else wrapper/name
        assert sha(p)==value['sha256'],name
    checks=[]
    for args in (['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],['ps','-eo','pid,ppid,comm,etimes']):
        r=subprocess.run(args,capture_output=True,text=True);checks.append(dict(args=args,rc=r.returncode,stdout=r.stdout,stderr=r.stderr))
    dump(out/'postflight.json',dict(verified_delivery_files=len(manifest),participant_is_symlink=Path('/participant').is_symlink(),checks=checks))
    sys.path.insert(0,str(EXP/'code'));from frozen_scorer import evaluate
    inputs=EXP/'public_inputs_v002/pingpang';joint=run/'joint/pingpang'
    score=evaluate(inputs/'manifest.json',inputs/'gt_public.jsonl',joint/'predictions.jsonl',joint/'run_status.json')
    dump(out/'public_score.json',score)
    files=[]
    for sub in ('environment_v001','deployment_v001','deployment_recovery_v001','acceptance_v001','speed_alignment_v001','joint_recheck_v001','joint_recheck_v002'):
        for p in (EXP/'runs'/sub).rglob('*'):
            if p.is_file() and 'trt_cache' not in p.parts and p.suffix not in ('.engine','.plan'):files.append(p)
    # Inline shell metadata may contain a literal trailing newline escape; fix only own metadata serialization.
    for name in ('installed_versions.json','warm_cache.json','current_resources.json','basketball_warm_cache.json','current_v002_timing.json','historical_v002_timing.json'):
        p=EXP/'analysis'/name
        if p.exists():
            text=p.read_text()
            if text.endswith(chr(92)+'n'):p.write_text(text[:-2]+'\n')
            json.loads(p.read_text());files.append(p)
    files.extend(p for p in (EXP/'logs').glob('*.log') if p.is_file())
    files.extend(out.glob('*.json'))
    dump(out/'manifest.json',dict(files={p.relative_to(EXP).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(files))}))
    files.append(out/'manifest.json');archive=EXP/'delivery/acceptance_v001_results.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for p in sorted(set(files)):tar.add(p,arcname=p.relative_to(EXP).as_posix())
    receipt=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(set(files)),scores=score['scores'])
    dump(EXP/'delivery/acceptance_v001_results_receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
