"""Freeze the independently verified streaming candidate and deployment bundle."""
import argparse
import ast
import hashlib
import json
import tarfile
from datetime import datetime,timezone,timedelta
from pathlib import Path


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args()
    w=a.workspace;e=w/'experiments/20261015_z_auto_trial';parent=e/'versions/v004';v=e/'versions/v005'
    assert not (v/'source_manifest.json').exists()
    lock=read(parent/'source_manifest.json')
    for rel,digest in lock['sources'].items():assert sha(parent/rel)==digest,rel
    for run_id in ['streaming_motion_v001','streaming_lifecycle_v003','streaming_interruptions_v002']:
        assert read(e/'runs'/run_id/'run_status.json')['status']=='ok',run_id
    tested=read(e/'analysis/streaming_lifecycle_v003.json')['runtime_sources']
    for rel,digest in tested.items():assert sha(v/rel)==digest,rel+' changed since lifecycle check'
    assert read(e/'analysis/streaming_motion_v001.json')['total_registered_frames']==1279
    for item in read(v/'official_sources.json')['small_files']:
        p=v/item['path']
        if not p.exists():
            assert '/public_data/' in item['path'];p=w/item['path']
        assert sha(p)==item['sha256']
    stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
    provenance=read(v/'provenance.json');provenance['streaming_v005']=dict(created_at=stamp,
        parent_manifest_sha256=sha(parent/'source_manifest.json'),workers=8,inflight_limit=16,
        worker_idle_expiry_sec=.05,changes=['Advance fixed reference selection as original frames arrive',
            'Bounded CPU registration overlaps subsequent detector/decode work','Explicit normal/reset/error join and finite abandoned tasks',
            'Report overlap lifecycle, finish wait and Linux process high-water RSS'],
        fixed_input_results_preserved=True,weights_and_event_rules_unchanged=True,full_GPU_speed_pending=True)
    dump(v/'provenance.json',provenance)
    sources={}
    for p in sorted(v.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or 'public_data' in p.parts:continue
        if p.suffix.lower() in ['.pyc','.zip','.pt','.pth','.onnx']:continue
        rel=p.relative_to(v).as_posix()
        if rel=='source_manifest.json':continue
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'))
        sources[rel]=sha(p)
    changed={rel for rel,digest in lock['sources'].items() if sources.get(rel)!=digest}
    expected={'README.md','provenance.json'}|{'participant/pingpang/participant/z_auto_v001/'+n for n in ['config.json','engine.py','solution.py']}
    assert changed==expected,changed
    assert set(sources)-set(lock['sources'])=={'streaming_parent_source_manifest.json','participant/pingpang/participant/z_auto_v001/streaming.py'}
    manifest=dict(lock,created_at=stamp,sources=sources,acceleration_version='v005',
                  streaming_parent_manifest_sha256=sha(parent/'source_manifest.json'),changed_parent_files=sorted(changed))
    dump(v/'source_manifest.json',manifest)
    package=e/'delivery/z_auto_v005_streaming.tar.gz'
    with tarfile.open(package,'x:gz') as tar:
        for rel in list(sources)+['source_manifest.json','participant/pingpang/participant/z_auto_v001/runtime_dependencies.zip']:
            p=v/rel;tar.add(p,arcname=p.relative_to(w).as_posix())
        for n in ['run_streaming.py','analyze_streaming.py','profile_streaming_server.py','hydrate_server.py','frozen_scorer.py']:
            p=e/'code'/n;ast.parse(p.read_text(encoding='utf-8'));tar.add(p,arcname=p.relative_to(w).as_posix())
    with tarfile.open(package) as tar:
        members=tar.getmembers()
        for member in members:
            assert member.isfile()
            assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==sha(w/member.name)
    receipt=dict(version='v005',created_at=stamp,source_files=len(sources),official_files_verified=49,
        source_manifest_sha256=sha(v/'source_manifest.json'),parent_manifest_sha256=sha(parent/'source_manifest.json'),
        package_sha256=sha(package),package_bytes=package.stat().st_size,package_members=len(members),
        changed_parent_files=sorted(changed),server_speed_pending=True,default_entry_changed=False)
    dump(e/'analysis/streaming_v005_receipt.json',receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
