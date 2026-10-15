"""Verify and package a complete independent handoff, without data or caches."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from verify_delivery import verify
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_v006_delivery';v=e/'versions/v001'
assert not (v/'source_manifest.json').exists();checked=verify(w,v);assert checked['status']=='ok'
test=json.loads((e/'analysis/entries_v002.json').read_text(encoding='utf-8'));assert test['status']=='ok'
for p,h in test['runtime_sources'].items():assert sha(v/p)==h,p+' changed since import/configuration check'
files={}
for p in sorted(v.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts or 'public_data' in p.parts:continue
 if p.suffix.lower() in ['.pyc','.pt','.pth','.onnx','.zip']:continue
 files[p.relative_to(v).as_posix()]=sha(p)
manifest=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),default_entry='participant.solution:Solution',explicit_joint_entry='participant.delivery_v006.solution:Solution',parent_version='v006',small_files=files,assets=json.loads((v/'assets.json').read_text()),full_joint_GPU_run_pending=True,submission_pending=True);dump(v/'source_manifest.json',manifest)
members=list(files)+['source_manifest.json']+[x['path'] for x in manifest['assets']]
assert len(members)==len(set(members));total=sum((v/p).stat().st_size for p in members);assert total<50*1024**3
package=e/'delivery/交付候选_v006_待联合验收.zip';assert not package.exists()
with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 with zipfile.ZipFile(w/'participant.zip') as official:
  for p in members:
   name='v006_delivery_v001/'+p;z.write(v/p,arcname=name)
   mode=(official.getinfo(p).external_attr>>16 & 0o777) if p in official.namelist() else 0o644
   info=z.getinfo(name);info.create_system=3;info.external_attr=(0o100000|mode)<<16
with zipfile.ZipFile(package) as z:
 assert len(z.infolist())==len(members)
 for p in members:
  assert hashlib.sha256(z.read('v006_delivery_v001/'+p)).hexdigest()==sha(v/p),p
receipt=dict(status='complete_handoff_prepared_not_yet_submission_ready',package=str(package),bytes=package.stat().st_size,sha256=sha(package),members=len(members),uncompressed_bytes=total,small_source_files=len(files),runtime_assets=len(manifest['assets']),source_manifest_sha256=sha(v/'source_manifest.json'),all_member_hashes_verified=True,official_boundary=checked,full_joint_GPU_run_pending=True,GPU_runs_this_task=0,model_forwards_this_task=0)
dump(e/'analysis/package_receipt.json',receipt);print(json.dumps(receipt,indent=2))
