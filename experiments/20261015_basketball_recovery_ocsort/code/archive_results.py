"""Archive compact evidence and source hashes; data and predictions remain local."""
import argparse, datetime, hashlib, importlib.metadata, json, pathlib, shutil, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    for n in ['run','local-root','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    proc=json.loads((a.run/'process.json').read_text(encoding='utf-8')); assert proc['exit_code']==0
    verify=json.loads((a.run/'verification.json').read_text(encoding='utf-8'))
    assert verify['integrity_before_after_passed'] and not verify['frozen_assets_changed']
    copies={a.run/n:n for n in ['protocol.json','process.json','verification.json','replay_verification.json',
        'low_pool_diagnosis.json','comparison.json','transitions.json','integrity_before.txt','integrity_after.txt']}
    copies.update({a.run/n/'run_status.json':n+'_run_status.json' for n in ['D_C1','A_recovery','B_OCSORT']})
    copies.update({a.local_root/'view/verification.json':'view_verification.json',
        a.local_root/'view/screenshots.json':'review_screenshots.json',a.local_root/'view/review_examples.json':'review_examples.json',
        a.local_root/'console.log':'console.txt',a.local_root/'render.log':'render_console.txt'})
    for p,name in copies.items():
        assert p.stat().st_size<1024*1024 and not(a.output/name).exists(),p
        shutil.copyfile(p,a.output/name)
    code=pathlib.Path(__file__).resolve().parent
    large=[a.run/n/'predictions.jsonl' for n in ['D_C1','A_recovery','B_OCSORT']]
    large.extend(a.run/n/'trace.jsonl' for n in ['D_C1','A_recovery','B_OCSORT'])
    large.extend(a.local_root/n for n in ['实验结果.md','查看实验对照.html'])
    assets={'local_root':str(a.local_root.resolve()),'formal_run':str(a.run.resolve()),
        'bulk_artifacts':[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in large],
        'helper_sources':{str(p):sha(p) for p in code.glob('*.py')},
        'OC_SORT_vendor':str(a.local_root/'vendor/OC_SORT'),'OC_SORT_commit':'8462e7e729a93ccd3bd995c0a79a890336cb3a0b',
        'filterpy_source_zip':str(a.local_root/'vendor/filterpy-1.4.5.zip'),
        'training_runs':0,'detector_runs':0,'cache_full_dataset_runs':4,'heldout_inference':False,'server_synced':False}
    (a.output/'asset_locations.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2),encoding='utf-8')
    environment={'python':sys.version,'executable':sys.executable,
        'packages':{x:importlib.metadata.version(x) for x in ['numpy','scipy','onnxruntime','av','opencv-python','Pillow','imageio-ffmpeg']},
        'installed_or_upgraded_dependencies':[],'filterpy_helper_functions_vendored_only':True}
    (a.output/'environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Small evidence archived; no video, weight, detector cache or predictions copied to Git.')

if __name__=='__main__': main()
