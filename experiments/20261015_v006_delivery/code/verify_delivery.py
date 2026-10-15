"""Verify official boundary, offline asset hashes and exact frozen algorithms."""
import argparse,ast,hashlib,json,zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def verify(w,v):
 parent=w/'experiments/20261015_z_auto_trial/versions/v006';sources=read(parent/'source_manifest.json')['sources'];allowed={'participant/pingpang/participant/solution.py','participant/pingpang/participant/e03_e06_v001/solution.py','participant/pingpang/participant/e06_v001/solution.py'}
 inherited=0;changed=[]
 for p,h in sources.items():
  assert sha(parent/p)==h,p+' parent modified'
  if not p.startswith('participant/'):continue
  target=v/p
  if sha(target)!=h:changed.append(p)
  else:inherited+=1
 assert set(changed)==allowed,changed
 for name in ['e03_e06_v001','e06_v001']:
  rel='participant/pingpang/participant/'+name+'/solution.py';expected=(parent/rel).read_bytes().replace(b'from ..solution import Solution as OfficialSolution',b'from ..official_reference import Solution as OfficialSolution');assert (v/rel).read_bytes()==expected
 with zipfile.ZipFile(w/'participant.zip') as z:
  protected=[]
  for name in z.namelist():
   if not name.startswith('participant/') or name.endswith('/'):continue
   parts=Path(name).parts
   if len(parts)>3 and parts[2]=='participant':continue
   if 'public_data' in parts:continue
   target=v/name
   if not target.exists():continue
   assert target.read_bytes()==z.read(name),name+' official framework changed';protected.append(name)
  assert (v/'participant/pingpang/participant/official_reference.py').read_bytes()==z.read('participant/pingpang/participant/solution.py')
  assert (v/'participant/basketball/participant/solution.py').read_bytes()==z.read('participant/basketball/participant/solution.py')
  # The existing workspace's default is never replaced by delivery preparation.
  assert (w/'participant/pingpang/participant/solution.py').read_bytes()==z.read('participant/pingpang/participant/solution.py')
 assets=read(v/'assets.json');missing=[]
 for x in assets:
  p=v/x['path']
  if not p.exists():missing.append(x['path']);continue
  assert sha(p)==x['sha256'],x['path']
  if x.get('bytes') is not None:assert p.stat().st_size==x['bytes']
 for p in v.rglob('*.py'):
  if '__pycache__' not in p.parts:ast.parse(p.read_text(encoding='utf-8'))
 # All participant-local auxiliary code is in the runtime tree, no experiment imports.
 resource=v/'participant/pingpang/participant/delivery_v006/resources.py'
 assert sha(resource)==sha(w/'experiments/20261015_z_auto_trial/code/inspect_cpu_capacity.py')
 return dict(status='ok' if not missing else 'assets_missing',unchanged_inherited_files=inherited,allowed_changed_files=changed,official_framework_files_exact=len(protected),official_basketball_reference_exact=True,original_workspace_default_preserved=True,asset_files=len(assets),missing_assets=missing,full_joint_GPU_run_pending=True,actual_platform_submission_pending=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--version',type=Path);ap.add_argument('--output',type=Path);a=ap.parse_args();v=a.version or a.workspace/'experiments/20261015_v006_delivery/versions/v001';r=verify(a.workspace,v)
 if a.output:a.output.write_bytes((json.dumps(r,indent=2)+'\n').encode())
 print(json.dumps(r,indent=2))
 if r['status']!='ok':raise SystemExit(2)
