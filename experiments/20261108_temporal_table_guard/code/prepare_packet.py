"""Seal fixed LOFO table forwards and old/new complete runtime checks, without GT."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import server_temporal_batch as batch

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
PARENT=ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle'
PARENT_SHA='83dbfccfb1b57c8a1ffcb17122796c67c47ca2f2401ba2c5917053580d60e74d'
PACKAGE=EXP/'versions/v001/participant/pingpang/participant/table_guard_temporal_v001'
WHITE=ROOT/'experiments/20261102_research_foundation/data/development_videos.json'
NATIVE=ROOT/'experiments/20261102_research_foundation/cache/native121'
INDEX=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json'
LONG_IDS=['05_001','16_001','17_001','20_001','22_001','23_005']
SERVER_BASE='/mnt/storage/experiments/20261108_temporal_table_guard/server_batches/temporal_v001'
read,sha,save,exact,require=batch.read,batch.sha,batch.save,batch.exact,batch.require


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchors',type=Path,default=EXP/'runs/anchors_v001/temporal_anchors.json')
    parser.add_argument('--output',type=Path,default=EXP/'runs/packet_v001')
    args=parser.parse_args(); args.output=args.output.resolve(); args.anchors=args.anchors.resolve()
    require(not args.output.exists(),'Preserve existing packet output')
    exact(PARENT/'PAYLOAD_MANIFEST.json',PARENT_SHA)
    inventory=read(PARENT/'PAYLOAD_MANIFEST.json'); parent_plan=read(PARENT/'data/full_runtime_plan.json')
    anchors=read(args.anchors); allowed=set(read(WHITE)['video_ids'])
    require(anchors['schema']=='temporal_table_anchors.v1' and anchors['protected33_used'] is False
            and {v['video_id'] for v in anchors['videos']}==allowed and len(allowed)==121,'Anchor development scope differs')
    files={}
    for row in inventory['files']:
        path=PARENT/row['path']; exact(path,row['sha256']); files[row['path']]=path
    prefix='version/participant/pingpang/participant/'
    sources=sorted(p for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    require(any(p.name=='solution.py' for p in sources),'Temporal runtime not ready')
    for path in sources:
        member=prefix+'table_guard_temporal_v001/'+path.relative_to(PACKAGE).as_posix()
        require(member not in files,'New module collides with frozen parent'); files[member]=path
    files['code/server_temporal_batch.py']=EXP/'code/server_temporal_batch.py'
    files['rules/AGENTS.md']=ROOT/'AGENTS.md'
    files['data/temporal_protocol.json']=EXP/'protocol_v001.json'
    files['data/development121_ids.json']=WHITE
    packed=deepcopy(anchors)
    packed.pop('fold_models',None)
    for video in packed['videos']:
        for anchor in video['anchors']:
            image=args.anchors.parent/anchor['image']; exact(image,anchor['image_sha256'])
            member='anchors/'+anchor['image']; files[member]=image; anchor['image']=member
    models=[]; seen=set(); original_meta=read(PARENT/parent_plan['table_metadata_asset']['path'])
    generated={}
    for model in sorted(anchors['fold_models'],key=lambda x:x['fold_id']):
        path=Path(model['path']); exact(path,model['sha256'])
        membership=read(path.parent/'membership.json'); fit=read(path.parent/'receipt.json')
        val=set(membership['validation_video_ids']); trained=set(membership['train_video_ids'])
        require(fit['state']=='complete' and fit['model']['sha256']==model['sha256']
            and membership['fit_id']==model['fold_id'] and val==set(model['validation_video_ids'])
            and not val&trained and val|trained==allowed and not seen&val,'Original LOFO fit identity differs')
        seen|=val; name='table_lofo/'+model['fold_id']
        files[name+'/model_final.pth']=path
        metadata=dict(original_meta,weights_sha256=model['sha256'],training_scope='source-held-out:'+membership['held_out_family'])
        generated[name+'/metadata.json']=metadata
        models.append(dict(fold_id=model['fold_id'],weights=name+'/model_final.pth',metadata=name+'/metadata.json',
            sha256=model['sha256'],held_out_family=membership['held_out_family'],
            validation_video_ids=sorted(val),train_video_ids=sorted(trained),
            original_membership_sha256=sha(path.parent/'membership.json'),original_receipt_sha256=sha(path.parent/'receipt.json')))
    require(seen==allowed and len(models)==10,'Incomplete source-held-out model membership')
    meta_by_id={v['video_id']:v for v in read(NATIVE/'manifest.json')['videos']}
    indexed={v['clip_id']:v for v in read(INDEX)['clips']}
    long_meta=[]; long_clips=[]
    for vid in LONG_IDS:
        require(vid in allowed,'Long video is not development')
        clip,index_meta=indexed[vid],meta_by_id[vid]
        require(index_meta['n_frames']==clip['frame_count'],'Long native index differs')
        source=NATIVE/clip['path']; exact(source,clip['media_sha256'])
        files['input_long/'+clip['path']]=source
        long_meta.append(index_meta); long_clips.append(dict(clip,video_id=vid))
    generated['input_long/manifest.json']=dict(videos=long_meta)
    generated['data/long_native_index.json']=dict(schema='native_long6_runtime.v1',clips=long_clips,
        frame_count=sum(v['frame_count'] for v in long_clips),role='Runtime only; full121 weights are not LOFO accuracy')
    generated['data/temporal_anchors.json']=packed
    public_index=read(PARENT/'data/native_index.json')
    plan=dict(schema='temporal_table_batch.v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
        training_runs=0,scoring_runs=0,GT_read=False,protected33_used=False,
        source_payload_manifest_sha256=PARENT_SHA,source_anchor_manifest_sha256=sha(args.anchors),
        anchors_manifest='data/temporal_anchors.json',folds=models,
        arms=[dict(arm=a,dataset=d,entrypoint=e) for a,d,e in batch.ARMS],
        datasets=dict(public15=dict(input='input',manifest='input/manifest.json',native_index='data/native_index.json',
                         videos=15,frames=public_index['frame_count'],decoder='gpu'),
                      long6=dict(input='input_long',manifest='input_long/manifest.json',native_index='data/long_native_index.json',
                         videos=6,frames=sum(v['frame_count'] for v in long_clips),decoder='cpu')),
        engine=parent_plan['engine'],table_asset=parent_plan['table_asset'],table_metadata_asset=parent_plan['table_metadata_asset'],
        head_assets=parent_plan['head_assets']['DENSE_UNION'],masked_gap_asset=parent_plan['masked_gap_asset'],
        anchors_seconds=600,per_arm_seconds=600,launcher_seconds=2400,
        estimated_open_minutes=[15,25],estimate_only=True,
        protocol_sha256=sha(EXP/'protocol_v001.json'),
        inference_source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        long_runtime_scope='Same-input CPU/native-PTS cost and applicability; not public-GPU score or LOFO accuracy')
    generated['data/temporal_plan.json']=plan
    args.output.mkdir(parents=True); bundle=args.output/'bundle'
    for name,source in files.items():
        target=bundle/name; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(source,target)
    for name,value in generated.items(): save(bundle/name,value)
    rows=[dict(path=p.relative_to(bundle).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
          for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json',dict(schema='temporal_table_packet.v1',files=rows,external_assets=inventory['external_assets']))
    batch.verify_assets(bundle,allow_missing_external=True)
    archive=args.output/'temporal_table_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for row in rows:z.write(bundle/row['path'],row['path'])
        z.write(bundle/'PAYLOAD_MANIFEST.json','PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None and len(z.namelist())==len(rows)+1,'ZIP CRC/member count failed')
        for row in rows: require(hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256'],'ZIP member changed')
    checked=subprocess.run([sys.executable,'-B',str(bundle/'code/server_temporal_batch.py'),'--bundle-root',str(bundle),
        '--output',str(args.output/'plan_check')],capture_output=True,text=True)
    (args.output/'plan_check.log').write_text(checked.stdout+checked.stderr,encoding='utf-8')
    require(checked.returncode==0 and read(args.output/'plan_check/batch_receipt.json')['model_runs_started']==0,'Local plan-only failed')
    execute=['python','-u','-B','bundle/code/server_temporal_batch.py','--bundle-root','bundle',
             '--output','runs/temporal_v001','--execute']
    job=dict(server_base=SERVER_BASE,archive_local_path=archive.relative_to(ROOT).as_posix(),archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),verify_command=['python','-B','code/server_temporal_batch.py','--bundle-root','.',
        '--output','../deploy_plan_only'],execute_command=execute,status_paths=['runs/temporal_v001/batch_receipt.json'],timeout_seconds=2400)
    save(args.output/'job.json',job)
    receipt=dict(completed=True,**job,files=len(rows),plan_sha256=sha(bundle/'data/temporal_plan.json'),
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'),local_plan_only_exit_code=0,
        zip_crc_and_member_hashes_valid=True,server_connections=0,training_runs=0,model_calls=0,scoring_runs=0)
    save(args.output/'receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
