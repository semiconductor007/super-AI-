"""Independent delivery copy of frozen v006; original workspace stays intact."""
import argparse,hashlib,json,os,shutil,zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def link(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert sha(dst)==sha(src)
 else:os.link(src,dst)

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_v006_delivery';parent=w/'experiments/20261015_z_auto_trial/versions/v006';v=e/'versions/v001';assert not v.exists()
lock=json.loads((parent/'source_manifest.json').read_text(encoding='utf-8'))
for p,h in lock['sources'].items():assert sha(parent/p)==h,p
assert sha(w/'participant.zip')=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
for rel in lock['sources']:
 if not rel.startswith('participant/'):continue
 dst=v/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/rel,dst)
pp=v/'participant/pingpang/participant';bb=v/'participant/basketball/participant'
original=pp/'solution.py';shutil.copyfile(original,pp/'official_reference.py')
for name in ['e06_v001','e03_e06_v001']:
 p=pp/name/'solution.py';data=p.read_bytes();old=b'from ..solution import Solution as OfficialSolution';assert data.count(old)==1;p.write_bytes(data.replace(old,b'from ..official_reference import Solution as OfficialSolution'))
for base in [pp,bb]:(base/'delivery_v006').mkdir()
(pp/'solution.py').write_bytes(b'"""Delivery-only official default entry; frozen v006 algorithms."""\nfrom .delivery_v006.solution import Solution\n')
(pp/'delivery_v006/__init__.py').write_bytes(b'')
(bb/'delivery_v006/__init__.py').write_bytes(b'')
(bb/'delivery_v006/solution.py').write_bytes(b'"""Explicit shared entry keeps basketball on its official reference."""\nfrom ..solution import Solution\n')
resource=w/'experiments/20261015_z_auto_trial/code/inspect_cpu_capacity.py';shutil.copyfile(resource,pp/'delivery_v006/resources.py')
(pp/'delivery_v006/solution.py').write_bytes('''"""Official-entry adapter with visible-quota-based finish configuration."""
import os
from ..z_auto_v001.solution import Solution as CandidateSolution
from .resources import inspect

class Solution(CandidateSolution):
    def prepare(self, context):
        requested = os.environ.get('Z_AUTO_FINISH_WORKERS')
        if requested not in (None, '8', '16'):
            raise ValueError('Z_AUTO_FINISH_WORKERS must be 8 or 16')
        capacity = inspect()
        available = capacity['recommended_finish_workers']
        selected = min(int(requested), available) if requested is not None else available
        super().prepare(context)
        # reset creates workers later; this changes only the finish bound.
        self.finish_workers = selected
        context.info.update(delivery_version='v006_delivery_v001',
                            delivery_algorithm='frozen v006',
                            delivery_cpu_capacity=capacity,
                            delivery_requested_finish_workers=requested,
                            z_auto_finish_workers=selected,
                            delivery_finish_selection='visible CPU quota; unknown -> 8')
'''.encode())
assets=[]
for item in json.loads((parent/'runtime_assets.json').read_text(encoding='utf-8')):
 rel=item['path'];target=v/rel;source=parent/rel
 if not source.exists():source=w/rel
 if not source.exists() and rel.endswith('weights/e06/table_epoch4.pth'):source=e/'weights/table_epoch4.pth'
 if source.exists():link(source,target);assert sha(target)==item['sha256'];available=True
 else:available=False
 assets.append(dict(path=rel,sha256=item['sha256'],bytes=item.get('bytes'),local_available=available))
with zipfile.ZipFile(w/'participant.zip') as archive:
 for name in ['participant/pingpang/participant/weights/ball.onnx','participant/basketball/participant/weights/player.onnx']:
  data=archive.read(name);target=v/name
  if target.exists():assert sha(target)==hashlib.sha256(data).hexdigest()
  else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
  if name not in [r['path'] for r in assets]:assets.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),local_available=True))
  # Original reference code must be an exact preserved copy, not recreated.
 assert (pp/'official_reference.py').read_bytes()==archive.read('participant/pingpang/participant/solution.py')
 assert (bb/'solution.py').read_bytes()==archive.read('participant/basketball/participant/solution.py')
dump(v/'assets.json',assets);dump(v/'provenance.json',dict(parent_version='v006',parent_source_manifest_sha256=sha(parent/'source_manifest.json'),official_zip_sha256=sha(w/'participant.zip'),resource_helper_sha256=sha(resource),shared_default_modified=False,changes='Only entry adapters, preserved original base import paths, and finish-resource selection after unchanged prepare',official_default_entry='participant.solution:Solution',explicit_joint_entry='participant.delivery_v006.solution:Solution',full_joint_GPU_run_pending=True))
dump(e/'analysis/build_receipt.json',dict(status='source_copy_complete',version=str(v),missing_assets=[x['path'] for x in assets if not x['local_available']],parent_source_files=len(lock['sources'])))
print(json.dumps(dict(version=str(v),assets=assets),indent=2))
