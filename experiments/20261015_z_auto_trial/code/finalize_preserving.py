"""Freeze v006 only after source-matched local correctness acceptance."""
import argparse,ast,hashlib,json,tarfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_z_auto_trial';parent=e/'versions/v005';v=e/'versions/v006';assert not (v/'source_manifest.json').exists()
lock=read(parent/'source_manifest.json')
for p,h in lock['sources'].items():assert sha(parent/p)==h,p
for n in ['preserving_decode_v001','preserving_motion_v001','preserving_lifecycle_v001','preserving_interruptions_v001']:
 assert read(e/'runs'/n/'run_status.json')['status']=='ok'
 tested=read(e/'analysis'/f'{n}.json')['runtime_sources']
 for p,h in tested.items():
  normalized=p.replace('\\','/')
  target=(v/'participant/pingpang/participant/z_auto_v001'/normalized) if '/' not in normalized else v/normalized
  assert sha(target)==h,'Runtime changed since '+n+': '+p
assert read(e/'analysis/preserving_motion_v001.json')['total_registered_frames']==1279
assert read(e/'analysis/preserving_cpu_quota_checks.json')['status']=='ok'
# Topology, z model and exact preprocessing expression must be unchanged.
def table(p):return next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='TableModel')
def method(node,name):return next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name)
old=parent/'participant/pingpang/participant/z_auto_v001/models.py';new=v/'participant/pingpang/participant/z_auto_v001/models.py';ot,nt=table(old),table(new)
assert ast.dump(method(ot,'__init__'))==ast.dump(method(nt,'__init__'))
oi,nh=method(ot,'infer'),method(nt,'_heat')
assert [ast.dump(n) for n in oi.body[:3]]==[ast.dump(n) for n in nh.body[:3]]
assert ast.dump(oi.body[3].value)==ast.dump(nh.body[3].value)
for p in [old,new]:
 z=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ZModel')
 if p==old:old_z=ast.dump(z)
 else:assert old_z==ast.dump(z)
for item in read(v/'official_sources.json')['small_files']:
 p=v/item['path']
 if not p.exists():assert '/public_data/' in item['path'];p=w/item['path']
 assert sha(p)==item['sha256'],item['path']
stamp=datetime.now(timezone(timedelta(hours=8))).isoformat();provenance=read(v/'provenance.json');provenance['preserving_v006']=dict(created_at=stamp,parent_manifest_sha256=sha(parent/'source_manifest.json'),local_acceptance_passed=True,default_streaming_workers=8,default_finish_workers=8,optional_verified_finish_workers=16,correctness_and_generality_required=True,full_GPU_speed_pending=True,changes=['Original corner QC stops unused Gaussian fits','Explicit worker wake on join with idle-expiry fallback','Optional bounded 8 to 16 finish phase only after resource verification'])
dump(v/'provenance.json',provenance);sources={}
for p in sorted(v.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts or 'public_data' in p.parts:continue
 if p.suffix.lower() in ['.pyc','.zip','.pt','.pth','.onnx']:continue
 rel=p.relative_to(v).as_posix()
 if rel=='source_manifest.json':continue
 if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'))
 sources[rel]=sha(p)
changed={p for p,h in lock['sources'].items() if sources.get(p)!=h};expected={'README.md','provenance.json'}|{'participant/pingpang/participant/z_auto_v001/'+n for n in ['models.py','engine.py','streaming.py','solution.py']};assert changed==expected,changed
assert set(sources)-set(lock['sources'])=={'preserving_parent_source_manifest.json','participant/pingpang/participant/z_auto_v001/reference_decode.py'}
manifest=dict(lock,created_at=stamp,sources=sources,acceleration_version='v006',preserving_parent_manifest_sha256=sha(parent/'source_manifest.json'),changed_parent_files=sorted(changed));dump(v/'source_manifest.json',manifest)
tools=['run_preserving.py','analyze_preserving.py','profile_preserving_server.py','profile_preserving_motion_server.py','inspect_cpu_capacity.py','hydrate_server.py','frozen_scorer.py'];bundle=e/'delivery/z_auto_v006_preserving.tar.gz'
with tarfile.open(bundle,'x:gz') as tar:
 for rel in list(sources)+['source_manifest.json','participant/pingpang/participant/z_auto_v001/runtime_dependencies.zip']:
  p=v/rel;tar.add(p,arcname=p.relative_to(w).as_posix())
 for n in tools:
  p=e/'code'/n;ast.parse(p.read_text(encoding='utf-8'));tar.add(p,arcname=p.relative_to(w).as_posix())
 p=e/'analysis/preserving_profile_requests.json';tar.add(p,arcname=p.relative_to(w).as_posix())
with tarfile.open(bundle) as tar:
 members=tar.getmembers()
 for item in members:
  assert item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts
  assert hashlib.sha256(tar.extractfile(item).read()).hexdigest()==sha(w/item.name)
receipt=dict(version='v006',created_at=stamp,source_files=len(sources),source_manifest_sha256=sha(v/'source_manifest.json'),parent_manifest_sha256=sha(parent/'source_manifest.json'),official_files_verified=49,network_topology_and_normalization_AST_exact=True,z_model_AST_exact=True,package_sha256=sha(bundle),package_bytes=bundle.stat().st_size,package_members=len(members),server_speed_pending=True,default_entry_changed=False)
dump(e/'analysis/preserving_v006_receipt.json',receipt);print(json.dumps(receipt,indent=2))
