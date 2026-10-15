"""Keep compact reproducible evidence and hashes; preserve the first failed run."""
import argparse, datetime, hashlib, importlib.metadata, json, pathlib, shutil, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser()
    for name in ['run','local-root','output']:
        ap.add_argument('--'+name,type=pathlib.Path,required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    proc=json.loads((a.run/'process.json').read_text(encoding='utf-8')); assert proc['exit_code']==0
    check=json.loads((a.run/'verification.json').read_text(encoding='utf-8'))
    assert check['integrity_before_after_passed'] and not check['frozen_assets_changed']
    pairs={p:p.name for p in [a.run/n for n in ['protocol.json','process.json','comparison.json','attribution.json',
        'candidate_status_diagnosis.json','replay_verification.json','verification.json','review_examples.json',
        'integrity_before.txt','integrity_after.txt']]}
    pairs.update({a.run/n/'run_status.json':n+'_run_status.json' for n in ['C1','R1_raw','T1_birth06']})
    pairs.update({a.local_root/'view/verification.json':'view_verification.json',
        a.local_root/'view/screenshots.json':'review_screenshots.json',
        a.local_root/'console_v2.log':'console_v2.txt',a.local_root/'cause_summary.log':'cause_summary.txt',
        a.local_root/'render.log':'render_console.txt',a.local_root/'postprocess.json':'postprocess.json'})
    failed=a.run.parent/'fixed_two_factors'
    pairs.update({failed/'protocol.json':'failed_protocol.json',failed/'process.json':'failed_process.json',
        a.local_root/'console.log':'failed_console.txt'})
    # Recover and hash the sole prior source difference: console serialization.
    source=pathlib.Path(__file__).parent/'evaluate.py'
    old=source.read_bytes().replace(b'print(json.dumps(diag.plain({n:',b'print(json.dumps({n:')
    old=old.replace(b"for n,e in result['variants'].items()}),ensure_ascii=False,indent=2)",b"for n,e in result['variants'].items()},ensure_ascii=False,indent=2)")
    old=old.replace(b'print(json.dumps(diag.plain(attr),ensure_ascii=False,indent=2),flush=True)',
        b'print(json.dumps(attr,ensure_ascii=False,indent=2),flush=True)')
    prior=json.loads((failed/'protocol.json').read_text(encoding='utf-8'))
    expected=prior['hashes'][str(source.resolve())]
    assert hashlib.sha256(old).hexdigest()==expected,'Failed source reconstruction differs'
    for p,name in pairs.items():
        assert p.stat().st_size<1024*1024 and not (a.output/name).exists(),str(p)
        shutil.copyfile(p,a.output/name)
    (a.output/'failed_evaluate_source.py.txt').write_bytes(old)
    artifacts=[a.run/n/'predictions.jsonl' for n in ['C1','R1_raw','T1_birth06']]
    artifacts.extend(a.run/n/'trace.jsonl' for n in ['C1','R1_raw','T1_birth06'])
    artifacts.extend(a.run/n for n in ['all_C1_FN.jsonl','newly_missed.jsonl','recovered.jsonl'])
    artifacts.extend(a.local_root/n for n in ['查看漏检对照.html','漏检诊断与对照结果.md'])
    sourcefiles=sorted(pathlib.Path(__file__).parent.glob('*.py'))
    locations={'local_root':str(a.local_root.resolve()),'run':str(a.run.resolve()),
        'failure_preserved':str(failed.resolve()),'failed_evaluate_source_reconstructed_exact_sha256':expected,
        'source_files_final':{str(p.resolve()):sha(p) for p in sourcefiles},
        'local_artifacts':[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in artifacts],
        'full_detection_inference_runs':0,'training_runs':0,'cache_replays_successful':3,'cache_replays_failed_batch':3,
        'heldout_inference':False,'data_video_weights_in_git':False}
    save(a.output/'asset_locations.json',locations)
    save(a.output/'environment.json',{'python':sys.version,'executable':sys.executable,
        'packages':{x:importlib.metadata.version(x) for x in ['numpy','scipy','onnxruntime','av','opencv-python','Pillow','imageio-ffmpeg']},
        'timing':'cached tracker replay, not inference FPS'})
    print('Small results archived; failure source exact hash verified; bulk artifacts remain local.')

if __name__=='__main__': main()
