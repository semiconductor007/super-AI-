"""Package completed full-run evidence without large TensorRT caches."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1]
    assert Path(a.run_id).name==a.run_id and a.run_id not in ('','.','..')
    run=exp/'runs'/a.run_id;status=json.loads((run/'batch_status.json').read_text(encoding='utf-8'))
    assert status['status'] in ('ok','failed'),'run still active'
    archive=run/'evidence.tar.gz';assert not archive.exists(),'new archive required'
    lock=json.loads((exp/'versions/v001/source_manifest.json').read_text(encoding='utf-8'))
    if status['status']=='ok':
        for rel,h in lock['sources'].items():assert sha(exp/'versions/v001'/rel)==h,rel
    files={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file()
           and 'trt_cache' not in p.relative_to(run).parts and p.name not in ('received_identity.json','evidence.tar.gz')}
    (run/'received_identity.json').write_text(json.dumps(files,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with tarfile.open(archive,'w:gz') as tar:
        for rel in list(files)+['received_identity.json']:tar.add(run/rel,arcname=rel)
    receipt=dict(status=status['status'],raw_files=len(files),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
                 frozen_sources_post_run_verified=len(lock['sources']) if status['status']=='ok' else None)
    (run/'evidence_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))

if __name__=='__main__':main()
