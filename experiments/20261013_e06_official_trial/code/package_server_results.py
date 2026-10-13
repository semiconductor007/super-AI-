"""Package completed small raw evidence, excluding TRT engines and weights."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from zoneinfo import ZoneInfo


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True)
    ap.add_argument('--failed-run',default='full_v001');ap.add_argument('--allow-failed',action='store_true');a=ap.parse_args()
    for name in (a.run_id,a.failed_run):
        if Path(name).name!=name or name in ('.','..'):raise ValueError('Invalid run identifier')
    exp=Path(__file__).resolve().parents[1]
    status=json.loads((exp/'runs'/a.run_id/'batch_status.json').read_text(encoding='utf8'))
    if status['status']!='ok' and not (a.allow_failed and status['status']=='failed'):
        raise ValueError('Collect only after completed batch; failure requires explicit flag')
    root=exp.parents[1];version=exp/'versions/v001'
    lock=json.loads((version/'source_manifest.json').read_text(encoding='utf8'))
    for rel,h in lock['version_sources'].items():
        if sha(version/rel)!=h:raise ValueError(f'Frozen source changed: {rel}')
    shared={name:dict(actual_sha256=sha(root/f'participant/{name}/participant/solution.py'),
                     original_sha256=lock['version_sources'][f'participant/{name}/participant/solution.py'])
            for name in ('pingpang','basketball')}
    files=[]
    for name in (a.run_id,a.failed_run):
        for p in (exp/'runs'/name).rglob('*'):
            if (p.is_file() and 'trt_cache' not in p.parts and p.suffix in ('.json','.jsonl','.log','.txt')):
                files.append(p)
    files.extend(p for p in exp.glob('launch_*.log') if p.is_file())
    identity=dict(collected_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        batch=status,source_manifest_sha256=sha(version/'source_manifest.json'),
        protocol_sha256=sha(exp/'protocol.json'),
        runtime_sources={rel:sha(version/rel) for rel in lock['version_sources']},
        helper_sources={p.name:sha(p) for p in sorted((exp/'code').glob('*.py'))},
        actual_weights={n:dict(path=str(version/row['path']),sha256=sha(version/row['path']))
                        for n,row in json.loads((exp/'protocol.json').read_text(encoding='utf8'))['weights'].items()},
        current_server_git_head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        rules_file_exists=(root/'AGENTS.md').exists(),shared_default_hashes=shared,
        shared_default_matches_original=all(p['actual_sha256']==p['original_sha256'] for p in shared.values()),
        our_shared_default_write=False)
    analysis=exp/'analysis';analysis.mkdir(exist_ok=True)
    ip=analysis/f'remote_identity_{a.run_id}.json'
    if ip.exists():raise FileExistsError(ip)
    ip.write_text(json.dumps(identity,indent=2)+'\n',encoding='utf8');files.append(ip)
    receipt=dict(files={p.relative_to(exp).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    rp=analysis/f'result_receipt_{a.run_id}.json'
    rp.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');files.append(rp)
    archive=analysis/f'results_{a.run_id}.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:
        for p in files:tar.add(p,arcname=p.relative_to(exp).as_posix(),recursive=False)
    print(json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=len(files))))


if __name__=='__main__':main()
