"""Seal the exact default-entry candidate and verify every ZIP member."""
import hashlib
import json
import zipfile
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1];V=EXP/'versions/v001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    checks=json.loads((EXP/'analysis/entry_checks.json').read_text(encoding='utf-8'));assert checks['status']=='ok'
    for name,h in checks['source_hashes'].items():assert sha(V/name)==h,name
    provenance=json.loads((V/'provenance.json').read_text(encoding='utf-8'))
    for a in provenance['assets']:assert sha(V/a['path'])==a['sha256']
    files={p.relative_to(V).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(V.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    assert 'PACKAGE_MANIFEST.json' not in files,'Already sealed'
    dump(V/'PACKAGE_MANIFEST.json',dict(created_at=datetime.now().astimezone().isoformat(),version='gap_v002_20261016',files=files,
        full_default_entry_GPU_acceptance='pending',actual_competition_submission='not performed'))
    sums=''.join(f"{x['sha256']}  {name}\n" for name,x in files.items())+sha(V/'PACKAGE_MANIFEST.json')+'  PACKAGE_MANIFEST.json\n'
    (V/'SHA256SUMS').write_bytes(sums.encode())
    files.update({'PACKAGE_MANIFEST.json':dict(sha256=sha(V/'PACKAGE_MANIFEST.json'),bytes=(V/'PACKAGE_MANIFEST.json').stat().st_size),
                  'SHA256SUMS':dict(sha256=sha(V/'SHA256SUMS'),bytes=(V/'SHA256SUMS').stat().st_size)})
    package=EXP/'delivery/gap_v002_85.17_20261016.zip';package.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'participant.zip') as official,zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        names=set(official.namelist())
        for name in files:
            z.write(V/name,arcname='gap_v002_20261016/'+name)
            mode=(official.getinfo(name).external_attr>>16 & 0o777) if name in names else 0o644
            info=z.getinfo('gap_v002_20261016/'+name);info.create_system=3;info.external_attr=(0o100000|mode)<<16
    with zipfile.ZipFile(package) as z:
        assert len(z.infolist())==len(files)
        for name,x in files.items():assert hashlib.sha256(z.read('gap_v002_20261016/'+name)).hexdigest()==x['sha256'],name
    receipt=dict(status='archive_verified',archive=package.name,bytes=package.stat().st_size,sha256=sha(package),members=len(files),
        uncompressed_bytes=sum(x['bytes'] for x in files.values()),runtime_assets=len(provenance['assets']),official_boundary_files=provenance['protected_files_exact'],
        all_archive_members_sha_verified=True,entry_checks_sha256=sha(EXP/'analysis/entry_checks.json'),model_forwards=0,training=0,server_connections=0,
        full_default_entry_GPU_acceptance='pending',actual_competition_submission='not performed')
    dump(EXP/'analysis/package_receipt.json',receipt)
    (package.parent/(package.name+'.sha256')).write_bytes((receipt['sha256']+'  '+package.name+'\n').encode())
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
