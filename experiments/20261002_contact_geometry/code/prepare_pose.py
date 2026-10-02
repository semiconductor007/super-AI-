"""Verified fixed-environment preflight and official COCO pose weight acquisition."""
import hashlib,json,subprocess,sys,urllib.request
from pathlib import Path
import torch,torchvision
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights

ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_contact_geometry'
rows=[]
for task in ('pingpang','basketball'):
    base=ROOT/'participant'/task
    for name,args in [('integrity.py',['--verify']),('scripts/check_env.py',[])]:
        result=subprocess.run([sys.executable,str(base/name),*args],cwd=base,text=True,capture_output=True)
        rows.append(dict(task=task,script=name,exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
        print(task,name,result.returncode,result.stdout,result.stderr,flush=True)
        if result.returncode:raise RuntimeError('Official preflight failed')
print('versions',torch.__version__,torchvision.__version__,flush=True)
print('devices',[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],flush=True)
(EXP/'analysis/preflight.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
for name in ('AGENTS.md','STATUS.md','participant/pingpang/participant/blurball_solution.py'):
    print('READ',name,(ROOT/name).read_text(),flush=True)
weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
url=weights.url; print('verified torchvision weight URL',url,flush=True)
dest=ROOT/'participant/pingpang/participant/weights/table_contact/keypoints_coco.pth'
if not dest.exists():
    tmp=dest.with_suffix('.download')
    urllib.request.urlretrieve(url,tmp)
    # Verify URL's upstream SHA prefix before accepting a local checkpoint.
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
    assert digest.startswith(Path(url).stem.rsplit('-',1)[-1]),digest
    tmp.rename(dest)
digest=hashlib.sha256(dest.read_bytes()).hexdigest()
assert digest.startswith(Path(url).stem.rsplit('-',1)[-1]),digest
row=dict(source_url=url,sha256=digest,bytes=dest.stat().st_size,architecture='keypointrcnn_resnet50_fpn',weights='COCO_V1',training_dataset='COCO',competition_data_training=False,competition_overlap='UNKNOWN',torch=str(torch.__version__),torchvision=str(torchvision.__version__))
(EXP/'analysis/pose_weight.json').write_text(json.dumps(row,indent=2))
print('POSE_WEIGHT',json.dumps(row),flush=True)
