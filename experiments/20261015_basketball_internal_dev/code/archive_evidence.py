"""Verify source videos and archive small evidence only; never copy data/weights/predictions."""
import argparse, hashlib, importlib.metadata, json, pathlib, platform, shutil, sys

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ['input','run','result-root','inventory','prior-protocol','output']:
        ap.add_argument('--'+name,required=True,type=pathlib.Path)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((a.run/'protocol.json').read_text(encoding='utf-8'))
    prior=json.loads(a.prior_protocol.read_text(encoding='utf-8'))
    assert protocol['config']==prior['config']
    runtime={f:h for f,h in protocol['hashes_before'].items() if '/participant/' in f.replace('\\','/')}
    assert runtime and all(prior['hashes_before'].get(f)==h for f,h in runtime.items())
    (a.output/'frozen_runtime_comparison.json').write_text(json.dumps({
        'prior_public_protocol':str(a.prior_protocol.resolve()),'prior_protocol_sha256':sha(a.prior_protocol),
        'config_unchanged':True,'all_runtime_sources_and_weights_unchanged':True,
        'compared_files':runtime},ensure_ascii=False,indent=2),encoding='utf-8')
    packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','onnxruntime','av','opencv-python','Pillow','imageio-ffmpeg']}
    (a.output/'environment.json').write_text(json.dumps({'python':sys.version,'executable':sys.executable,
        'platform':platform.platform(),'packages':packages,'actual_backend':'onnxruntime_cpu','ort_intra_op_threads':4},
        ensure_ascii=False,indent=2),encoding='utf-8')
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    inv=json.loads(a.inventory.read_text(encoding='utf-8'))
    inventory={x['path']:x for x in inv['files']}
    videos=[]
    for v in manifest['videos']:
        path=(a.input/v['path']).resolve()
        entry=inventory['videos/'+path.name]
        h=sha(path)
        assert h==entry['sha256'] and path.stat().st_size==entry['bytes'],v['video_id']
        videos.append({'video_id':v['video_id'],'path':str(path),'bytes':path.stat().st_size,
            'sha256':h,'matches_original_archive_audit':True})
    evidence={'archive_sha256':inv['archive_sha256'],'videos':videos,
        'all_9_source_videos_verified':len(videos)==9}
    (a.output/'input_video_verification.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    copies={a.run/'protocol.json':'run_protocol.json',a.run/'process.json':'run_process.json',
        a.run/'output/run_status.json':'run_status.json',a.run/'verification.json':'run_verification.json',
        a.run/'console.log':'run_console.txt',a.run/'integrity_before.log':'integrity_before.txt',
        a.run/'integrity_after.log':'integrity_after.txt',
        a.result_root/'analysis/replay_verification.json':'replay_verification.json',
        a.result_root/'analysis/comparison.json':'comparison.json',
        a.result_root/'analysis/fp_policy_sensitivity.json':'fp_policy_sensitivity.json',
        a.result_root/'view/verification.json':'view_verification.json',
        a.result_root/'postprocess_logs/processes.json':'postprocess_processes.json'}
    for src,name in copies.items():
        assert src.stat().st_size<1024*1024
        assert not (a.output/name).exists(),name
        shutil.copyfile(src,a.output/name)
    artifacts=[a.run/'detections.jsonl',a.run/'output/predictions.jsonl',
        a.result_root/'analysis/B0_replay_predictions.jsonl',a.result_root/'analysis/C1_replay_predictions.jsonl',
        a.result_root/'查看对照.html',a.result_root/'对照结果.md',
        *sorted((a.result_root/'postprocess_logs').glob('*.log'))]
    locations={'local_output_root':str(a.result_root.resolve()),'input':str(a.input.resolve()),
        'data_archive':{'path':inv['archive'],'sha256':inv['archive_sha256']},
        'git_shared_small_evidence':[name for name in copies.values()],
        'large_or_local_artifacts':[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in artifacts],
        'videos_and_weights_in_git':False,'holdout_inference':False}
    (a.output/'asset_locations.json').write_text(json.dumps(locations,ensure_ascii=False,indent=2),encoding='utf-8')
    print('9 source videos match archive audit; small evidence archived.')

if __name__=='__main__':
    main()
