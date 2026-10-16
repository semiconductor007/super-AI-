"""Build an independent V002 default-entry archive, without touching shared code."""
import ast
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/20261016_gap_speed/versions/v002'
TARGET=EXP/'versions/v001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def main():
    assert not TARGET.exists(),'Refuse overwriting delivery'
    official=ROOT/'participant.zip'
    assert sha(official)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    parent_sources=read(PARENT/'source_manifest.json')['sources']
    for name,h in parent_sources.items():assert sha(PARENT/name)==h,name
    for name in parent_sources:
        if not name.startswith('participant/') or 'public_data' in Path(name).parts:continue
        out=TARGET/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PARENT/name,out)
    pp=TARGET/'participant/pingpang/participant'
    shutil.copyfile(pp/'solution.py',pp/'official_reference.py')
    patched=[]
    for module in ['e06_v001','e03_e06_v001']:
        p=pp/module/'solution.py';src=p.read_bytes()
        before=b'from ..solution import Solution as OfficialSolution'
        after=b'from ..official_reference import Solution as OfficialSolution'
        assert src.count(before)==1
        p.write_bytes(src.replace(before,after));patched.append(p.relative_to(TARGET).as_posix())
    (pp/'solution.py').write_bytes(b'"""Delivery entry: frozen gap-speed V002, no algorithm changes."""\nfrom .z_gap_v001.solution import Solution\n')
    patched.append('participant/pingpang/participant/solution.py')
    assets=[]
    asset_source=ROOT/'experiments/20261015_v006_delivery/versions/v001'
    for item in read(asset_source/'assets.json'):
        source=asset_source/item['path'];out=TARGET/item['path']
        assert sha(source)==item['sha256'];out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,out);assert sha(out)==item['sha256']
        assets.append(dict(path=item['path'],sha256=item['sha256'],bytes=out.stat().st_size,included=True))
    assert len(assets)==6
    protected=[]
    with zipfile.ZipFile(official) as z:
        for name in z.namelist():
            if name.endswith('/') or 'public_data' in Path(name).parts:continue
            if len(Path(name).parts)>3 and Path(name).parts[2]=='participant':continue
            if (TARGET/name).exists():
                assert (TARGET/name).read_bytes()==z.read(name),name
                protected.append(name)
        assert (pp/'official_reference.py').read_bytes()==z.read('participant/pingpang/participant/solution.py')
        assert (TARGET/'participant/basketball/participant/solution.py').read_bytes()==z.read('participant/basketball/participant/solution.py')
        assert (ROOT/'participant/pingpang/participant/solution.py').read_bytes()==z.read('participant/pingpang/participant/solution.py')
    changed=[]
    for name,h in parent_sources.items():
        if not name.startswith('participant/') or 'public_data' in Path(name).parts:continue
        if sha(TARGET/name)!=h:changed.append(name)
    assert set(changed)==set(patched),changed
    for p in TARGET.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    provenance=dict(created_at=datetime.now().astimezone().isoformat(),version='gap_speed_v002_delivery_v001',
        baseline_code_commit='64377702966dbdae5b75f281b2c11298c02de3c5',actual_gpu_execution_commit='b99b0aa41ba6b8470f4fbe290d3017a0fea6e185',
        parent_source_manifest_sha256=sha(PARENT/'source_manifest.json'),official_zip_sha256=sha(official),
        default_entry='participant.solution:Solution',pingpang_actual_class='participant.z_gap_v001.solution:Solution',
        basketball='original official reference; teammate integration pending',allowed_delivery_changes=patched,
        preserved_official_reference='participant/pingpang/participant/official_reference.py',protected_files_exact=len(protected),
        measured_public_development_result=dict(accuracy_points=60.1715357813,total_points=85.1715357813,fps=[50.5,50.6],tp=78,fp=27,fn=14,prediction_sha256='4a97b76143d2df587eff23b537330c6dd7a8bf089782032b0837784ebf5ac4a8'),
        timing_scope='Historical explicit-entry dual-4090 warm-engine run. Not a new delivery default-entry GPU result or hidden score.',
        full_default_entry_GPU_acceptance='pending',actual_competition_submission='not performed',assets=assets,
        excludes=['training data','public videos and GT','TRT engines','predictions and logs','credentials','experiments runtime dependencies'])
    dump(TARGET/'provenance.json',provenance)
    dump(EXP/'analysis/build_receipt.json',dict(status='built',**provenance))
    print(json.dumps(dict(status='built',protected_files=len(protected),assets=len(assets),asset_bytes=sum(x['bytes'] for x in assets),changed_files=changed),indent=2))

if __name__=='__main__':main()
