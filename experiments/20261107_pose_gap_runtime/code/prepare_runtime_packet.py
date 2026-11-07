"""Prepare one sealed public four-arm batch plus independent native121 probe.

Preparation requires successful head numeric and current integration receipts.
This script is local only; no model execution, scoring or network connection.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
PRIOR=ROOT/'experiments/20261107_masked_gap_decision/runs/packet_v001/bundle'
PRIOR_MANIFEST_SHA='9ab58a13aa053cba9cf68d16519397a00af45c2f161dd775483369c7575eb1b3'
PRIOR_PLAN_SHA='e36ebe09c734d8fd8dfb8a35fc4f6d538a30db3ed7a07231361425444ab82e4a'
VERSION=EXP/'versions/v001/participant';INNER=VERSION/'pingpang/participant'
SERVER_BASE='/mnt/storage/experiments/20261107_pose_gap_runtime/server_batches/runtime_and_channels_v001'
VISUAL_SHA='fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'
VISUAL_MEMBER='version/participant/pingpang/participant/weights/public/keypointrcnn_resnet50_fpn_coco-fc266e95.pth'
VISUAL_SERVER='/mnt/storage/experiments/20261107_pose_event_evidence/server_batches/missing_pose_v001/weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth'
ARMS={'MASKED_GAP_A':'participant.masked_gap_v001.solution:Solution',
      'POSE_GAP_A':'participant.pose_gap_v001.solution:Solution',
      'POSE_GAP_B':'participant.pose_gap_v001.solution:Solution',
      'MASKED_GAP_B':'participant.masked_gap_v001.solution:Solution'}

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exact(p,d):
    if sha(p)!=d:raise ValueError('File identity differs: '+str(p))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def load_batch():
    path=EXP/'code/server_pose_gap_batch.py'
    sys.path.insert(0,str(PRIOR/'code'))
    spec=importlib.util.spec_from_file_location('pose_gap_packet_batch',path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    if value.ARMS!=ARMS:raise ValueError('Batch arm order/entrypoints differ')
    return value

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=EXP/'runs/packet_v002')
    parser.add_argument('--runtime-receipt',type=Path,default=EXP/'analysis/runtime_checks_v001.json')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve existing packet output')
    exact(PRIOR/'PAYLOAD_MANIFEST.json',PRIOR_MANIFEST_SHA)
    exact(PRIOR/'data/full_runtime_plan.json',PRIOR_PLAN_SHA)
    inventory=read(PRIOR/'PAYLOAD_MANIFEST.json');parent=read(PRIOR/'data/full_runtime_plan.json')
    fitpath=EXP/'analysis/pose_deployment_v001.json';fit=read(fitpath)
    if not (fit['checks']['passed'] and fit['checks']['rows']==1184 and fit['checks']['all_rejection_decisions_exact']
            and fit['fit']['fits_completed']==1 and fit['fit']['epochs']==80 and fit['fit']['training_rows']==796
            and fit['additional263_training_rows']==0 and fit['public_training']==0 and not fit['protected33_used']):
        raise ValueError('Fixed deployment fit/numeric checks incomplete')
    head=EXP/'weights/pose_gap_v001/head.json';exact(head,fit['weights_sha256'])
    replay=read(args.runtime_receipt)
    if replay.get('passed') is not True or not replay.get('source_sha256'):
        raise ValueError('Current integration has not passed with source identities')
    for name,digest in replay['source_sha256'].items():exact(ROOT/name,digest)
    if replay.get('weights_sha256',fit['weights_sha256'])!=fit['weights_sha256']:
        raise ValueError('Integration used different deployment head')
    ballpath=EXP/'data/ball_channels_plan.json';ball=read(ballpath)
    prepared=read(EXP/'analysis/ball_channels_preparation_v001.json')
    if not prepared['prepared'] or not ball['checks']['passed'] or ball['videos']!=121 or ball['frames']!=19778:
        raise ValueError('Native121 probe not ready')
    exact(ballpath,prepared['plan_sha256'])
    for name,digest in prepared['source_sha256'].items():exact(ROOT/name,digest)
    files={}
    for row in inventory['files']:
        name=row['path']
        if name.startswith(('version/participant/','input/')) or name in (
                'code/public_heads_batch.py','code/server_dense_batch.py','code/server_gap_batch.py','data/native_index.json'):
            exact(PRIOR/name,row['sha256']);files[name]=PRIOR/name
    def add(name,source):
        if name in files:raise ValueError('New file collides with frozen parent: '+name)
        files[name]=source
    sources=[p for p in sorted((INNER/'pose_gap_v001').rglob('*.py')) if '__pycache__' not in p.parts]
    if {p.name for p in sources}!={'features.py','head.py','runtime.py','solution.py','visual.py'}:
        raise ValueError('Complete new pose runtime package required')
    for source in sources:
        rel=source.relative_to(ROOT).as_posix()
        if rel not in replay['source_sha256']:raise ValueError('Runtime source absent from passed integration: '+rel)
        exact(source,replay['source_sha256'][rel]);add('version/participant/'+source.relative_to(VERSION).as_posix(),source)
    for row in ball['required_runtime_additions']:
        source=ROOT/row['workspace_source'];exact(source,row['sha256'])
        add('version/participant/pingpang/'+row['destination'],source)
    for name in ('ball_channels_plan.json','ball_channels_videos.json','ball_channels_historical.jsonl'):
        files['data/'+name]=EXP/'data'/name
    for row in ball['local_inputs'].values():exact(EXP/'data'/row['path'],row['sha256'])
    head_member='version/participant/pingpang/participant/weights/pose_gap_v001/head.json'
    add(head_member,head)
    for name in ('server_pose_gap_batch.py','probe_ball_channels.py'):files['code/'+name]=EXP/'code'/name
    files['rules/AGENTS.md']=ROOT/'AGENTS.md'
    files['data/pose_deployment_receipt.json']=fitpath
    files['data/integration_receipt.json']=args.runtime_receipt
    files['data/ball_channels_preparation_receipt.json']=EXP/'analysis/ball_channels_preparation_v001.json'
    base=parent['head_assets']['DENSE_UNION']
    plan=dict(schema='pose_gap_public15_and_native_channels.v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS,arm_order=list(ARMS),decoder='gpu',runs_per_arm=1,video_ids=parent['video_ids'],
        expected=dict(videos=15,frames=2109),head_assets=dict(DENSE_UNION=base,**{arm:base for arm in ARMS}),
        masked_gap_asset=parent['masked_gap_asset'],pose_head_asset=dict(path=head_member,sha256=fit['weights_sha256']),
        pose_visual_asset=dict(path=VISUAL_MEMBER,sha256=VISUAL_SHA),
        engine=parent['engine'],per_arm_seconds=600,launcher_seconds=1800,model_runs=4,training_runs=0,
        GT_read=False,protected33_used=False,spatial_models_loaded=True,
        table_model_loaded=False,lifting_model_loaded=False,pose_model_loaded=True,
        inputs='Exposed public15 runtime regression; separate development121 ball-channel diagnostic without GT.',
        estimated_open_minutes=[20,30],estimate_basis='About two minutes transfer plus four public runs and native121 diagnostic; estimate only, pending measurement.',
        timing=dict(primary='Official inference FPS plus prepare/infer/total; process wall separately',
            stages='Original dense+gap, pose image/forward/head/cache breakdown; native121 probe separate.',
            resources='Existing process-tree RSS and GPU0 samples',comparison='ABBA fixed order; report repeat variation, no assumed acceleration.'),
        ball_channels=dict(plan_path='data/ball_channels_plan.json',plan_sha256=sha(ballpath),
            runner_path='code/probe_ball_channels.py',output_subdirectory='ball_channels',videos=121,frames=19778,
            timeout_seconds=ball['runner']['timeout_seconds'],GT_read=False),
        failure='Preserve failure evidence and stop; no automatic retry.',
        official_parent_manifest_sha256=parent['official_parent_manifest_sha256'],official_parent_files=parent['official_parent_files'],
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        deployment_receipt_sha256=sha(fitpath),runtime_replay_receipt_sha256=sha(args.runtime_receipt),
        new_runtime_source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources})
    external=list(inventory['external_assets'])+[dict(path=VISUAL_MEMBER,bytes=237034793,sha256=VISUAL_SHA,server_source=VISUAL_SERVER)]
    batch=load_batch()  # Root completes the batch before this script is run.
    args.output.mkdir(parents=True);bundle=args.output/'bundle'
    for name,source in files.items():
        target=bundle/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    save(bundle/'data/full_runtime_plan.json',plan)
    rows=[dict(path=p.relative_to(bundle).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(bundle.rglob('*')) if p.is_file()]
    manifest=dict(schema='pose_gap_runtime_packet.v1',files=rows,external_assets=external,GT_event_files=False,
        public_videos=15,development121_metadata_only=True,protected33_used=False,frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA)
    save(bundle/'PAYLOAD_MANIFEST.json',manifest);batch.verify_assets(bundle,allow_missing_external=True)
    archive=args.output/'pose_gap_runtime_and_channels_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for row in rows:z.write(bundle/row['path'],row['path'])
        z.write(bundle/'PAYLOAD_MANIFEST.json','PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        expected={r['path'] for r in rows}|{'PAYLOAD_MANIFEST.json'}
        if z.testzip() is not None or len(z.namelist())!=len(expected) or set(z.namelist())!=expected:raise ValueError('ZIP CRC/membership differs')
        for row in rows:
            if hashlib.sha256(z.read(row['path'])).hexdigest()!=row['sha256']:raise ValueError('ZIP source hash differs')
        z.extractall(args.output/'fresh_unpack') # Locally assembled and verified whitelist only.
    batch.verify_assets(args.output/'fresh_unpack',allow_missing_external=True)
    result=subprocess.run([sys.executable,'-B',str(bundle/'code/server_pose_gap_batch.py'),'--bundle-root',str(bundle),
        '--output',str(args.output/'plan_check')],capture_output=True,text=True)
    (args.output/'plan_check.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('Local plan-only validation failed')
    check=read(args.output/'plan_check/batch_receipt.json')
    if not check['plan_validated'] or check['model_runs_started']!=0:raise ValueError('Plan-only validation started work or failed')
    execute=['python','-u','-B','bundle/code/server_pose_gap_batch.py','--bundle-root','bundle','--output','runs/runtime_and_channels_v001','--execute']
    receipt=dict(completed=True,archive=str(archive.resolve()),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),files=len(rows),
        external_assets=external,payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'),plan_sha256=sha(bundle/'data/full_runtime_plan.json'),
        server_base=SERVER_BASE,execute_command=execute,launcher_timeout_seconds=1800,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),EXP/'code/server_pose_gap_batch.py',EXP/'code/pose_runtime_transport.py')},
        runtime_replay_receipt_sha256=sha(args.runtime_receipt),server_connections=0,model_calls=0,scoring_runs=0,local_plan_only_exit_code=result.returncode)
    save(args.output/'receipt.json',receipt)
    save(EXP/'analysis'/('packet_preparation_'+args.output.name.removeprefix('packet_')+'.json'),receipt)
    save(args.output/'job.json',dict(server_base=SERVER_BASE,archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        verify_command=['python','-B','code/server_pose_gap_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=execute,status_paths=['runs/runtime_and_channels_v001/batch_receipt.json'],timeout_seconds=1800))
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':main()
