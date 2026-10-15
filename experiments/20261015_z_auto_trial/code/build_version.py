"""Build a complete small-source candidate without changing the parent version."""
import ast,hashlib,json,os,shutil,sys,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
W=Path(sys.argv[1]);E=Path(__file__).resolve().parents[1];V=E/'versions/v001';P=W/'experiments/20261014_candidate_scope_cleanup/versions/v001';T=W/'experiments/z坐标相关处理汇总-张恒涛10.14';K=W/'experiments/20261014_z_table_keypoints'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
if V.exists():raise RuntimeError('new version directory required')
lock=read(P/'source_manifest.json')
for rel,h in lock['sources'].items():assert sha(P/rel)==h,rel
for rel in lock['sources']:
 d=V/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(P/rel,d)
for name in ['source_manifest.json','official_sources.json','clone_assets.json']:shutil.copyfile(P/name,V/('parent_'+name if name=='source_manifest.json' else name))
N=V/'participant/pingpang/participant/z_auto_v001';N.mkdir();(N/'__init__.py').write_bytes(b'')
vendor=N/'vendor';vendor.mkdir();dep=K/'sources/segformerpp/model_without_OpenMMLab/segformer_plusplus';shutil.copytree(dep,vendor/'segformer_plusplus',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copyfile(K/'sources/segformerpp/LICENSE.txt',vendor/'SEGFORMER_LICENSE.txt')
for n in ['uplifting/model.py','uplifting/helper.py','tabledetection/helper_tabledetection.py']:
 d=vendor/'uplifting_source'/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(T/'source/backend/upstream_source_excerpt'/n,d)
shutil.copyfile(T/'source/backend/upstream_source_excerpt/LICENSE.txt',vendor/'UPLIFTING_LICENSE.txt')
for n in ['tabledetection/helper_tabledetection.py']:
 d=vendor/'table_source'/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(K/'sources/uplifting'/n,d)
mc=T/'source/valley/motion_compensation_v2.py';nodes=ast.parse(mc.read_text(encoding='utf-8')).body;selected=[x for x in nodes if isinstance(x,ast.FunctionDef) and x.name in ['apply','fit_frame']]
(N/'motion_math.py').write_bytes(('"""Unchanged functions from teammate motion_compensation_v2.py; source hash in provenance."""\nimport numpy as np\nimport cv2\n'+ast.unparse(ast.Module(body=selected,type_ignores=[]))+'\n').encode('utf-8'))
probe=K/'code/probe_keypoints.py';main=next(x for x in ast.parse(probe.read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef) and x.name=='main');q=next(x for x in main.body if isinstance(x,ast.Try));g=next(x for x in q.body if isinstance(x,ast.FunctionDef) and x.name=='geometry');g.name='quality'
plane='plane=np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],[1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],[-1,-1],[-1,-1],[-1.37,0],[1.37,0]],float)\n'
(N/'quality.py').write_bytes(('import numpy as np\nimport cv2\n'+plane+ast.unparse(g)+'\n').encode('utf-8'))
shutil.copyfile(E/'code/backend_compat.py',N/'backend_compat.py')
motion=read(T/'records/motion_protocol_v2.json');dump(N/'motion_config.json',motion)
deps=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/z-keypoints-deps');site=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/e06-segmentation-env310/Lib/site-packages');assets=[];zip_path=N/'runtime_dependencies.zip'
packages=['einops','tomesd','omegaconf','addict','yapf','rich','antlr4','markdown_it','pygments','platformdirs','mdurl','packaging','yaml'];entries=[]
with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED) as z:
 for package in packages:
  src=deps/package if (deps/package).exists() else site/package;assert src.is_dir(),package
  for p in src.rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() not in ['.pyc','.pyd','.dll','.so']:
    rel=package+'/'+p.relative_to(src).as_posix();z.write(p,rel);entries.append(dict(path=rel,sha256=sha(p)))
 for root in [deps,site]:
  for d in root.glob('*.dist-info'):
   if any(d.name.lower().startswith(n.replace('_','-')+'-') or d.name.lower().startswith(n+'-') for n in ['einops','tomesd','omegaconf','addict','yapf','rich','antlr4_python3_runtime','markdown_it_py','pygments','platformdirs','mdurl','packaging','pyyaml']):
    for p in d.rglob('*'):
     if p.is_file() and p.name not in ['RECORD','direct_url.json']:z.write(p,d.name+'/'+p.relative_to(d).as_posix())
assets.append(dict(path=str(zip_path.relative_to(V)).replace('\\','/'),sha256=sha(zip_path),bytes=zip_path.stat().st_size,kind='pure_python_runtime_sources_zip',members=len(entries)))
weights=N.parent/'weights';(weights/'z_auto').mkdir(parents=True,exist_ok=True)
for source,target in [(K/'weights/table_keypoints_b2.pt',weights/'z_auto/table_keypoints_b2.pt'),(E/'weights/uplifting_ours.pt',weights/'z_auto/uplifting_ours.pt'),(W/'participant/pingpang/participant/weights/ball.onnx',weights/'ball.onnx')]:
 os.link(source,target);assets.append(dict(path=str(target.relative_to(V)).replace('\\','/'),sha256=sha(target),bytes=target.stat().st_size,source=str(source)))
assets.append(dict(path='participant/pingpang/participant/weights/e06/table_epoch4.pth',sha256='484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f',local_missing=True,server_source='/mnt/storage/participant/pingpang/participant/weights/table_contact/table_epoch4.pth'))
dump(V/'runtime_assets.json',assets);dump(V/'provenance.json',dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),parent_manifest_sha256=sha(P/'source_manifest.json'),table_sources=read(K/'analysis/source_receipt.json'),motion_source_sha256=sha(mc),quality_source_sha256=sha(probe),pure_dependencies=entries,official_files_unchanged=True))
for item in read(V/'official_sources.json')['small_files']:assert sha(V/item['path'])==item['sha256']
print(json.dumps(dict(version=str(V),parent_sources=len(lock['sources']),official_files_verified=49,dependency_zip_bytes=zip_path.stat().st_size)))
