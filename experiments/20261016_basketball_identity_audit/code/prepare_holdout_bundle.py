"""Freeze selected candidate and original holdout files without parsing holdout labels."""
import argparse, datetime, hashlib, io, json, pathlib, subprocess, tarfile

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    experiment=pathlib.Path('experiments/20261016_basketball_identity_audit'); files={}
    def add(path,name=None): files[name or path.relative_to(a.worktree).as_posix()]=path
    for name in ['bb_bytetrack_v1','bb_tracker_ablation_v1','bb_low_recovery_v1','bb_reid_v1',
                 'bb_reid_finetuned_v1','bb_detector_finetuned_v1','bb_tracklet_link_v1']:
        for path in (a.worktree/'participant/basketball/participant'/name).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts: add(path)
    for name in ['bb_bytetrack_v1.json','bb_tracker_ablation_v1.json','bb_low_recovery_v1.json','bb_tracklet_link_v1.json']:
        add(a.worktree/'participant/basketball/participant/configs'/name)
    for name in ['player.onnx','player_basketball_D1.onnx','osnet_x0_25_basketball_v1.onnx']:
        add(a.worktree/'participant/basketball/participant/weights'/name)
    for name in ['server_gpu_batch.py','server_frozen_holdout.py','standard_metrics.py','install_server_transfer.py']:
        add(a.worktree/experiment/'code'/name)
    for path in (a.trackeval/'trackeval').rglob('*.py'):
        add(path,(experiment/'vendor/TrackEval'/path.relative_to(a.trackeval)).as_posix())
    for path in a.trackeval.glob('LICENSE*'): add(path,(experiment/'vendor/TrackEval'/path.name).as_posix())
    runtime_hashes={name:sha(p) for name,p in files.items()}
    manifest=json.loads((a.holdout/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-holdout' and len(manifest['videos'])==8
    assert len({v['game'] for v in manifest['videos']})==4 and sum(v['n_frames'] for v in manifest['videos'])==6000
    original_manifest_sha=sha(a.holdout/'manifest.json'); videos=[]; input_hashes={}; raw_inputs={}
    for video in manifest['videos']:
        path=(a.holdout/video['path']).resolve(); name='videos/'+path.name
        add(path,(experiment/'input/frozen_holdout_v1'/name).as_posix()); input_hashes[name]=sha(path)
        videos.append(dict(video,path=name))
    manifest=dict(manifest,videos=videos)
    raw_inputs['manifest.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8')
    # Bytes are hashed and copied; labels are not parsed or inspected during preparation.
    raw_inputs['gt.jsonl']=(a.holdout/'gt.jsonl').read_bytes()
    for name,data in raw_inputs.items(): input_hashes[name]=hashlib.sha256(data).hexdigest()
    protocol={'created_at':datetime.datetime.now().astimezone().isoformat(),
        'candidate_base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.worktree,text=True).strip(),
        'original_holdout_manifest_sha256':original_manifest_sha,'original_gt_sha256':sha(a.holdout/'gt.jsonl'),
        'holdout_previously_inferred':False,'holdout_GT_parsed_during_preparation':False,
        'dataset':'frozen original8 videos/4 games; no re-sampling or label modification',
        'variants':['B0','D1_A','D1_L2'],'repeats':2,'all_predictions_before_GT_parse':True,
        'acceptance':{'IDF1_min':.6,'standard_MOTA_min':.6,'FN_FP_IDSW_each_below_B0':True,
            'minimum_both_full_GPU_FPS':50,'maximum_allowed_per_game_IDF1_or_MOTA_regression_vs_B0':.05},
        'no_holdout_threshold_tuning':True,'prerequisite':'successful actual full9 dev CPU entry equivalence before launching this GPU batch',
        'runtime_hashes':runtime_hashes,'input_hashes':input_hashes}
    raw_inputs['frozen_protocol.json']=json.dumps(protocol,ensure_ascii=False,indent=2).encode('utf-8')
    entries=[{'path':name,'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(files.items())]
    for name,data in raw_inputs.items():
        entries.append({'path':(experiment/'input/frozen_holdout_v1'/name).as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    transfer={'base_commit':protocol['candidate_base_commit'],'working_tree_sources_included_by_hash':True,
        'TrackEval_commit':'12c8791b303e0a0b50f753af204249e622d0281a','files':entries}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream,tarfile.open(fileobj=stream,mode='w') as archive:
        for name,path in sorted(files.items()): archive.add(path,arcname=name,recursive=False)
        for name,data in raw_inputs.items():
            info=tarfile.TarInfo((experiment/'input/frozen_holdout_v1'/name).as_posix()); info.size=len(data)
            archive.addfile(info,io.BytesIO(data))
        data=json.dumps(transfer,ensure_ascii=False,indent=2).encode('utf-8')
        info=tarfile.TarInfo('transfer_manifest.json'); info.size=len(data); archive.addfile(info,io.BytesIO(data))
    a.output.with_suffix('.manifest.json').write_text(json.dumps(transfer,ensure_ascii=False,indent=2),encoding='utf-8')
    a.output.with_suffix('.protocol.json').write_bytes(raw_inputs['frozen_protocol.json'])
    print(json.dumps({'archive':str(a.output),'bytes':a.output.stat().st_size,'files':len(entries),'sha256':sha(a.output),
        'holdout_inferred':False,'GT_parsed':False},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['worktree','holdout','trackeval','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
