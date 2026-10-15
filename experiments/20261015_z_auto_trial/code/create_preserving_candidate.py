"""Create an independent source snapshot; share unchanged local binary assets."""
import hashlib,json,os,shutil,sys
from pathlib import Path
w=Path(sys.argv[1]);e=w/'experiments/20261015_z_auto_trial';parent=e/'versions/v005';v=e/'versions/v006'
assert not v.exists()
lock=json.loads((parent/'source_manifest.json').read_text(encoding='utf-8'))
for rel,h in lock['sources'].items():
    p=parent/rel;assert hashlib.sha256(p.read_bytes()).hexdigest()==h,rel
    out=v/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
shutil.copyfile(parent/'source_manifest.json',v/'preserving_parent_source_manifest.json')
for rel in ['participant/pingpang/participant/z_auto_v001/runtime_dependencies.zip','participant/pingpang/participant/weights/z_auto/table_keypoints_b2.pt','participant/pingpang/participant/weights/z_auto/uplifting_ours.pt']:
    p=parent/rel;out=v/rel;out.parent.mkdir(parents=True,exist_ok=True);os.link(p,out)
print('Created v006 from',len(lock['sources']),'verified v005 source files')
