"""Exact label-free comparison payload and CPU identity verification."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SMOKE_IDS = ['00_001','01_001','05_001','06_001','10_001','13_001','17_001','19_001','21_001','22_001']
PLAN_SHA = 'a5f96b17ae6919c6efaba1fb5643ff876a69e484258a53b03625f55a9243ea08'
PARENT_MANIFEST_SHA = '34fcb422395534ffdca0b7e238b9197de97edf439513e5396d0945e51f920c32'
PROTOCOL_SHA = 'a74c83a6d417d35fb7cbcc909696c156fea65fd2f45a452bde4bbdd384046d28'
ID_SHAS = {'development_videos.json':'9cfc47ae2259a09e45fe62d9891cbbEafdbad6d6fca5eb9d58d8c54b28b32a5f'.lower(),
           'protected_videos.json':'891cfe5d8ae10316e0709be46a343b7c0fe4fac7e16984c7dacb06271388c117'}
CODE = ('reference_bundle.py','reference_parent_io.py','server_reference_batch.py')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def contained(base, name):
    rel=PurePosixPath(name)
    require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name and str(rel)==name,'Unsafe relative path')
    p=(Path(base)/name).resolve()
    require(p.is_relative_to(Path(base).resolve()),'Path escapes root')
    return p

def verify_bundle(base):
    base=Path(base).resolve()
    doc=load(base/'PAYLOAD_MANIFEST.json')
    require(doc['schema']=='reference_runtime_comparison_payload.v1','Wrong manifest')
    names=set()
    for row in doc['files']:
        name=row['path']; require(name not in names,'Duplicate manifest member'); names.add(name)
        p=contained(base,name)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Changed payload '+name)
    require(sha(base/'data/reference_runtime_protocol_v001.json')==PROTOCOL_SHA,'Changed runtime protocol')
    require(sha(base/'data/evidence_plan_v001.json')==PLAN_SHA,'Changed original fixed plan')
    for name,digest in ID_SHAS.items():
        require(sha(base/'data'/name)==digest,'Changed authorized ID list')
    allowed=set(load(base/'data/development_videos.json')['video_ids'])
    protected=set(load(base/'data/protected_videos.json')['video_ids'])
    require(len(allowed)==121 and len(protected)==33 and not allowed&protected,'Invalid ID boundary')
    plan=load(base/'data/evidence_plan_v001.json')
    require(plan['smoke_video_ids']==SMOKE_IDS and {v['video_id'] for v in plan['videos']}==allowed,'Plan IDs differ')
    require(set(SMOKE_IDS)<=allowed and not set(SMOKE_IDS)&protected,'Forbidden selected ID')
    for row in plan['source_data'].values():
        require(sha(contained(base,row['bundle_path']))==row['sha256'],'Changed original raw/native data')
    for row in plan['public_weights']:
        require(sha(contained(base,row['bundle_path']))==row['sha256'],'Changed public weights')
    wanted={v['bundle_media_path'] for v in plan['videos'] if v['selected_for_first_smoke']}
    require({n for n in names if n.startswith('input/')}==wanted and len(wanted)==10,'Media scope differs')
    actual={p.relative_to(base).as_posix() for p in (base/'version').rglob('*') if p.is_file()}
    require(actual=={n for n in names if n.startswith('version/')},'Unsealed runtime/weight member')
    require(not any(any(w in n.lower() for w in ('timeline','targets','gt_public','table_epoch4','temporal_best','ds_unified','contact_pair')) for n in names),'Forbidden artifact')
    return doc,plan

def source_files():
    old=ROOT/'experiments/20261103_native_dual_evidence/runs/plan_packet_v001/fresh_unpack'
    require(sha(old/'PAYLOAD_MANIFEST.json')==PARENT_MANIFEST_SHA,'Parent bundle manifest changed')
    rows=load(old/'PAYLOAD_MANIFEST.json')['files']
    files={}
    for row in rows:
        n=row['path']
        if n.startswith(('data/','input/','rules/','version/participant/pingpang/participant/weights/')):
            p=contained(old,n)
            require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Parent asset changed '+n)
            files[n]=p
    runtime=EXP/'versions/reference_runtime_v001/participant'
    for p in runtime.rglob('*'):
        if p.is_file():
            require(not p.is_symlink() and '__pycache__' not in p.parts and p.suffix!='.pyc','Runtime cache/link prohibited')
            files['version/participant/'+p.relative_to(runtime).as_posix()]=p
    for name in CODE:
        files['code/'+name]=EXP/'code'/name
    files['data/reference_runtime_protocol_v001.json']=EXP/'data/reference_runtime_protocol_v001.json'
    for name,digest in ID_SHAS.items():
        p=ROOT/'experiments/20261102_research_foundation/data'/name
        require(sha(p)==digest,'ID source changed'); files['data/'+name]=p
    require(all(p.is_file() for p in files.values()),'Missing prepared source')
    return files

def unpack(archive,dest):
    require(not dest.exists(),'Fresh unpack required')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist(); require(len(names)==len(set(names)) and z.testzip() is None,'ZIP inventory/CRC')
        doc=json.loads(z.read('PAYLOAD_MANIFEST.json')); rows={r['path']:r for r in doc['files']}
        require(set(names)==set(rows)|{'PAYLOAD_MANIFEST.json'},'ZIP inventory differs')
        for n in names:
            contained(dest,n)
            require(stat.S_IFMT(z.getinfo(n).external_attr>>16) in (0,stat.S_IFREG),'Nonregular archive member')
            blob=z.read(n)
            if n in rows:
                require(len(blob)==rows[n]['bytes'] and hashlib.sha256(blob).hexdigest()==rows[n]['sha256'],'ZIP SHA mismatch')
        dest.mkdir(parents=True)
        for n in names:
            p=contained(dest,n); p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(z.read(n))
    return verify_bundle(dest)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    if a.verify:
        doc,plan=verify_bundle(a.verify)
        print(json.dumps({'verified_files':len(doc['files']),'videos':10,'candidates_per_arm':143,'model_calls':0})); return 0
    require(a.output is not None and not a.output.exists(),'New package output required')
    files=source_files(); a.output.mkdir(parents=True)
    rows=[dict(path=n,bytes=p.stat().st_size,sha256=sha(p)) for n,p in sorted(files.items())]
    manifest=dict(schema='reference_runtime_comparison_payload.v1',created_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=PROTOCOL_SHA,parent_manifest_sha256=PARENT_MANIFEST_SHA,files=rows,
        contains_labels=False,contains_protected_payload=False,contains_old_team_weights=False)
    archive=a.output/'reference_runtime_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('PAYLOAD_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    fresh=a.output/'fresh_unpack'; unpack(archive,fresh)
    cmd=[sys.executable,'-B',str(fresh/'code/server_reference_batch.py'),'--bundle-root',str(fresh),'--output',str(a.output/'plan_only')]
    proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
    (a.output/'plan_only.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    save(a.output/'receipt.json',dict(schema='reference_runtime_package_receipt.v1',archive=str(archive),archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size,manifest_sha256=sha(fresh/'PAYLOAD_MANIFEST.json'),members=len(rows),
        plan_only_command=cmd,plan_only_exit_code=proc.returncode,models_loaded=0,ssh=0))
    require(proc.returncode==0,'Plan-only failed; preserve output')
    for row in rows:require(sha(files[row['path']])==row['sha256'],'Source changed during packaging')
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'plan_only_exit':0})); return 0

if __name__=='__main__':raise SystemExit(main())
