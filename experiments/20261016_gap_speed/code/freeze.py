"""Source/official-boundary verification and external-asset closure receipt."""
import ast
import hashlib
import io
import json
import tarfile
import zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path

W=Path(__file__).resolve().parents[3];E=Path(__file__).resolve().parents[1]
P=W/'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
for name in ['decode_v001','motion_v001','interruptions_v001','preprocess_v001']:
    assert read(E/'runs'/name/'run_status.json')['status']=='ok'
assert read(E/'analysis/preprocess_v001.json')['retained_for_GPU_trial']
assert read(E/'analysis/motion_v001.json')['total_registration_rows']==1279
sources={};official={}
with zipfile.ZipFile(W/'participant.zip') as z:
    for version in ['baseline','v001','v002']:
        v=E/'versions'/version;assert not (v/'source_manifest.json').exists()
        for p in v.rglob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
        sources[version]={p.relative_to(v).as_posix():sha(p) for p in sorted(v.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}
        official[version]=[]
        for name in z.namelist():
            if name.endswith('/'):continue
            p=v/name
            if p.is_file():
                assert p.read_bytes()==z.read(name),(version,name)
                official[version].append(name)
        r=v/'participant/pingpang/participant/z_auto_v001'
        modules={n:ast.parse((r/'models.py').read_text()) for n in ['model']}
        base=ast.parse((E/'versions/baseline/participant/pingpang/participant/z_auto_v001/models.py').read_text())
        def node(tree,name):return next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==name)
        assert ast.dump(node(base,'ZModel'))==ast.dump(node(modules['model'],'ZModel'))
        def init(tree):return next(x for x in node(tree,'TableModel').body if isinstance(x,ast.FunctionDef) and x.name=='__init__')
        assert ast.dump(init(base))==ast.dump(init(modules['model']))
        dump(v/'source_manifest.json',dict(version=version,created_at=now(),sources=sources[version],
            entry='participant.z_gap_v001.solution:Solution',models_unchanged=True,defaults_unchanged=True,
            external_assets='../../EXTERNAL_ASSETS.json',GPU_speed_verified=False))
allowed={'participant/pingpang/participant/z_auto_v001/models.py','participant/pingpang/participant/z_auto_v001/streaming.py'}
for version in ['v001','v002']:
    changed={n for n,h in sources['baseline'].items() if sources[version].get(n)!=h}
    assert changed==allowed,changed
    additions=set(sources[version])-set(sources['baseline'])
    expected={'participant/pingpang/participant/z_auto_v001/reference_decode.py'}
    if version=='v002':expected.add('participant/pingpang/participant/z_auto_v001/preprocess.py')
    assert additions==expected,additions
with zipfile.ZipFile(P/'evidence/研究与完整证据.zip') as z:
    n=next(n for n in z.namelist() if n.endswith('完整运行全部证据.zip'))
    with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
        requests={}
        for name in inner.namelist():
            if name.startswith('runs/Gap_A/diagnostics/') and name.endswith('_events.json'):
                vid=Path(name).name.replace('_events.json','')
                requests[vid]=[r['frame_id'] for r in json.loads(inner.read(name))['automatic_z']['reference_review']]
        assert len(requests)==15 and sum(map(len,requests.values()))==47
        dump(E/'analysis/profile_requests.json',requests)
receipt=dict(created_at=now(),status='local_checks_passed',runtime_versions=list(sources),
    official_present_files_verified={v:len(rows) for v,rows in official.items()},
    official_present_files=official,model_topology_and_Z_AST_exact=True,
    GPU_speed_verified=False,training_runs=0,model_forwards=0,
    protected_154_read=False,source_manifests={v:sha(E/'versions'/v/'source_manifest.json') for v in sources},
    checks={n:sha(E/'analysis'/f'{n}.json') for n in ['decode_v001','motion_v001','interruptions_v001','preprocess_v001']})
dump(E/'analysis/local_acceptance.json',receipt)
delivery=E/'delivery';delivery.mkdir(exist_ok=True)
bundle=delivery/'gap_speed_local_ready.tar.gz';assert not bundle.exists()
with tarfile.open(bundle,'w:gz') as tar:
    for folder in ['versions','code','analysis']:
        for p in sorted((E/folder).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:tar.add(p,arcname=p.relative_to(W).as_posix())
    tar.add(E/'EXTERNAL_ASSETS.json',arcname=(E/'EXTERNAL_ASSETS.json').relative_to(W).as_posix())
dump(delivery/'receipt.json',dict(sha256=sha(bundle),bytes=bundle.stat().st_size,
    description='Complete three code snapshots, bundled Python dependency ZIP, checks and server runner; no weights/videos'))
print(json.dumps({k:v for k,v in receipt.items() if k!='official_present_files'},ensure_ascii=False,indent=2))
