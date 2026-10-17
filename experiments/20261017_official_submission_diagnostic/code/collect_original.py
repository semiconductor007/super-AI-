"""Seal completed validation before shutdown; omit videos, weights and engine caches."""
import datetime,hashlib,json,subprocess,tarfile
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_official_submission_diagnostic')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    run=EXP/'runs/acceptance_v001';state=json.loads((run/'run_status.json').read_text())
    assert state['status']=='ok' and state['exit_code']==0 and len(state['completed'])==7
    summary=json.loads((run/'summary.json').read_text())
    manifest=json.loads((EXP/'analysis/original_manifest.json').read_text())['files']
    for rel,row in manifest.items():assert sha(Path('/')/rel)==row['sha256'],rel
    previous=Path('/opt/gap_v002_20261016');old=json.loads((previous/'PACKAGE_MANIFEST.json').read_text())['files']
    backup=previous/'participant_before_official_diag_v001'
    for rel,row in old.items():
        p=backup/Path(rel).relative_to('participant') if rel.startswith('participant/') else previous/rel
        assert sha(p)==row['sha256'],rel
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True)
    assert gpu.returncode==0 and not gpu.stdout.strip(),'Inspect running compute before shutdown'
    ps=subprocess.run(['ps','-eo','pid,ppid,comm,etimes'],capture_output=True,text=True)
    summary.update(original_files_verified=len(manifest),v002_backup_files_verified=len(old),
                   run=state,source_environment_unchanged=True,official_submission=False,
                   actual_exported_image_checked=False,hidden_score=None)
    dump(EXP/'analysis/acceptance_summary.json',summary)
    dump(EXP/'analysis/postflight.json',dict(checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
         original_files_verified=len(manifest),v002_backup_files_verified=len(old),gpu=dict(rc=gpu.returncode,stdout=gpu.stdout,stderr=gpu.stderr),
         processes=dict(rc=ps.returncode,stdout=ps.stdout),participant_is_symlink=Path('/participant').is_symlink()))
    paths=[]
    for base in ('analysis','code','logs','runs/acceptance_v001'):
        for p in sorted((EXP/base).rglob('*')):
            if p.is_file() and 'trt_cache' not in p.parts and '__pycache__' not in p.parts:paths.append(p)
    identities={p.relative_to(EXP).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
    member_manifest=EXP/'delivery/evidence_manifest.json';dump(member_manifest,dict(files=identities))
    archive=EXP/'delivery/official_acceptance_v001.tar.gz'
    with tarfile.open(archive,'x:gz') as t:
        for p in paths:t.add(p,arcname=p.relative_to(EXP).as_posix())
        t.add(member_manifest,arcname='delivery/evidence_manifest.json')
    receipt=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),verified_transfer_files=len(paths),
                 official_image_uploaded=False,official_submission=False)
    dump(EXP/'analysis/collection_receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
