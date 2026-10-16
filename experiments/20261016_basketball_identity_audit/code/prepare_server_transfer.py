"""Create a narrow, hashed runtime/diagnostic bundle; no datasets, credentials or framework changes."""
import argparse,hashlib,io,json,pathlib,subprocess,tarfile

def main(a):
    experiment=pathlib.Path('experiments/20261016_basketball_identity_audit')
    files={}
    packages=['bb_bytetrack_v1','bb_tracker_ablation_v1','bb_low_recovery_v1','bb_reid_v1',
        'bb_reid_finetuned_v1','bb_detector_finetuned_v1','bb_detector_reid_v1']
    for name in packages:
        for path in (a.worktree/'participant/basketball/participant'/name).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts: files[str(path.relative_to(a.worktree)).replace('\\','/')]=path
    for name in ['bb_bytetrack_v1.json','bb_tracker_ablation_v1.json','bb_low_recovery_v1.json']:
        path=a.worktree/'participant/basketball/participant/configs'/name; files[path.relative_to(a.worktree).as_posix()]=path
    for name in ['player_basketball_D1.onnx','osnet_x0_25_basketball_v1.onnx']:
        path=a.worktree/'participant/basketball/participant/weights'/name; files[path.relative_to(a.worktree).as_posix()]=path
    for name in ['server_gpu_batch.py','standard_metrics.py']:
        path=a.worktree/experiment/'code'/name; files[path.relative_to(a.worktree).as_posix()]=path
    for path in (a.trackeval/'trackeval').rglob('*.py'):
        files[(experiment/'vendor/TrackEval'/path.relative_to(a.trackeval)).as_posix()]=path
    for path in a.trackeval.glob('LICENSE*'): files[(experiment/'vendor/TrackEval'/path.name).as_posix()]=path
    report={'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.worktree,text=True).strip(),
        'working_tree_sources_included_by_hash':True,'TrackEval_commit':'12c8791b303e0a0b50f753af204249e622d0281a',
        'files':[{'path':name,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in sorted(files.items())]}
    raw=json.dumps(report,ensure_ascii=False,indent=2).encode('utf-8')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as archive:
        for name,path in sorted(files.items()): archive.add(path,arcname=name,recursive=False)
        info=tarfile.TarInfo('transfer_manifest.json'); info.size=len(raw); archive.addfile(info,io.BytesIO(raw))
    a.output.with_suffix('.manifest.json').write_bytes(raw)
    print(json.dumps({'archive':str(a.output),'bytes':a.output.stat().st_size,'files':len(files),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['worktree','trackeval','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
