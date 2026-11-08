"""Prepare the fixed visual-feature/20-fit visit; no network, fitting or scoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=EXP/'runs/packet_v001')
    parser.add_argument('--resume-training',action='store_true')
    parser.add_argument('--cache-manifest',type=Path)
    args=parser.parse_args();output=args.output.resolve()
    if output.exists(): raise FileExistsError('Choose a new packet directory')
    spec=importlib.util.spec_from_file_location('visual_packet_training',EXP/'code/train_visual_pair.py')
    train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
    paths=set(train.static_source_paths())
    manifest=read(train.DATASET/'manifest.json')
    for name,digest in manifest['output_sha256'].items():
        path=train.DATASET/name
        if sha(path)!=digest: raise ValueError('Dense dataset changed: '+name)
        paths.add(path)
    plan_path=EXP/'runs/plan_v001/plan.json';plan=read(plan_path)
    paths.add(plan_path)
    for info in [plan['rows'],plan['slots'],*plan['inputs'].values()]:
        path=ROOT/info['path']
        if sha(path)!=info['sha256']: raise ValueError('Feature input changed: '+info['path'])
        paths.add(path)
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name)!=digest: raise ValueError('Feature-plan source changed: '+name)
    paths.update((EXP/'code').glob('*.py'))
    paths.update((EXP/'versions').rglob('*.py'))
    initializer=train.RUNTIME/'participant/__init__.py'
    if initializer.is_file(): paths.add(initializer)
    bundle=output/'bundle';bundle.mkdir(parents=True)
    for path in sorted(paths):
        name=path.resolve().relative_to(ROOT).as_posix()
        target=bundle/'workspace'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    for path,target in [(EXP/'code/server_visual_batch.py',bundle/'code/server_visual_batch.py'),
        (ROOT/'experiments/20261103_heads_runtime_and_3d/code/public_heads_batch.py',bundle/'code/public_heads_batch.py'),
        (ROOT/'AGENTS.md',bundle/'rules/AGENTS.md')]:
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    batch=dict(schema='visual_feature_batch.v1',fits=20,full121_fit=False,public15_inference=False,
        protected33_used=False,feature_plan_sha256=sha(plan_path),server_video_root=plan['server_media']['root'],
        description='One frozen image extraction and paired T/TV ten-source fits; complete-chain scoring locally afterwards')
    if args.resume_training:
        if args.cache_manifest is None: raise ValueError('Verified cache receipt required')
        cached=read(args.cache_manifest)
        if not cached['complete'] or cached['counts']['valid_feature_rows']!=17028:
            raise ValueError('Incomplete previous visual cache')
        batch.update(reuse_visual_cache='/mnt/storage/experiments/20261108_visual_event_features/server_batches/visual_v001/runs/research_v001/features',
            reused_cache_manifest_sha256=sha(args.cache_manifest),fast_cuda=True)
    save(bundle/'data/batch_plan.json',batch)
    inventory=[dict(path=p.relative_to(bundle).as_posix(),sha256=sha(p),bytes=p.stat().st_size)
               for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json',dict(files=inventory))
    checked=subprocess.run([sys.executable,'-B',str(bundle/'code/server_visual_batch.py'),
        '--bundle-root',str(bundle),'--output',str(output/'plan_only')],capture_output=True,text=True,encoding='utf-8')
    (output/'plan_only_console.log').write_text(checked.stdout+checked.stderr,encoding='utf-8')
    if checked.returncode: raise RuntimeError('Prepared batch plan check failed')
    archive=output/'visual_features_v001.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zipped:
        for path in sorted(bundle.rglob('*')):
            if path.is_file(): zipped.write(path,path.relative_to(bundle).as_posix())
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None: raise ValueError('Archive CRC failed')
    suffix='visual_v002' if args.resume_training else 'visual_v001'
    job=dict(server_base='/mnt/storage/experiments/20261108_visual_event_features/server_batches/'+suffix,
        verify_command=['python','-B','code/server_visual_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_visual_batch.py','--bundle-root','bundle','--output','runs/research_v001','--execute'],
        status_paths=['runs/research_v001/batch_receipt.json','runs/research_v001/training/run_status.json'],
        timeout_seconds=5400,archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size)
    save(output/'job.json',job)
    receipt=dict(prepared_utc=datetime.now(timezone.utc).isoformat(),payload_files=len(inventory),
        payload_bytes=sum(r['bytes'] for r in inventory),**job,
        plan_only_passed=True,real_training_fits=0,new_scores=0,ssh=False,protected33_used=False)
    save(EXP/('analysis/server_packet_v002.json' if args.resume_training else 'analysis/server_packet_v001.json'),receipt)
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__': main()
