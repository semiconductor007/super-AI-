"""Bounded official C0/L/G1 native15 batch. Run only after user power-on.

No changes to shared /participant, defaults, environment versions or model logic.
The selected official decoder is checked before model inference; a failed input gate
stops the batch and preserves diagnostics rather than silently changing inputs.
CPU decoding is an explicitly recorded native-frame diagnostic, not formal GPU FPS.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf8'))


def verify(root, rows):
    for r in rows:
        assert sha(root/r['path']) == r['sha256'], str(root/r['path'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--experiment',type=Path,required=True)
    ap.add_argument('--run',required=True)
    ap.add_argument('--decoder',choices=['gpu','cpu'],default='gpu')
    options=ap.parse_args()
    exp=options.experiment.resolve()
    assert '/' not in options.run and '\\' not in options.run and options.run not in ('.','..')
    out=exp/'runs'/options.run
    out.mkdir(parents=True,exist_ok=False)
    receipt=dict(status='running',pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),commands=[],
                 arms=[],training_runs=0,decoder=options.decoder,
                 formal_gpu_decode_speed_test=options.decoder=='gpu',
                 candidate_slots=['C0','C1_reserved','L','G1'])
    env=os.environ.copy()
    env.pop('SOLUTION',None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    runtime=exp/'versions/v001/participant'
    input_root=exp/'cache/native15'
    manifest=read(exp/'runtime_manifest_g1.json')['files']
    parent_rows=read(exp/'versions/v001/parent_manifest.json')['parent_files']

    def call(args,name,cwd=runtime):
        log=out/(name+'.log')
        with log.open('w') as stream:
            result=subprocess.run(args,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        receipt['commands'].append(dict(command=[str(s) for s in args],cwd=str(cwd),
                                        log=log.relative_to(exp).as_posix(),exit_code=result.returncode))
        save(out/'batch_status.json',receipt)
        if result.returncode:
            raise RuntimeError('Failed '+name+'; see retained log')

    try:
        verify(runtime,manifest)
        frozen=read(exp/'analysis/native15_input_receipt.json')
        assert sha(input_root/'manifest.json') == frozen['manifest_sha256']
        assert sha(input_root/'source_map.json') == frozen['source_map_sha256']
        for r in frozen['files']:
            assert sha(input_root/r['path']) == r['sha256']
        call(['nvidia-smi','-L'],'gpu_inventory')
        busy=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name',
                             '--format=csv,noheader'],capture_output=True,text=True)
        (out/'gpu_processes.txt').write_text(busy.stdout+busy.stderr)
        assert busy.returncode == 0 and not busy.stdout.strip(), 'GPU occupied; do not interrupt teammate jobs'
        for task in ('pingpang','basketball'):
            call([sys.executable,str(runtime/task/'integrity.py'),'--verify'],task+'_integrity')
            call([sys.executable,str(runtime/task/'scripts/check_env.py')],task+'_environment')
        # Exact selected official decoder; no FPS/size conversion or frame remap.
        sys.path.insert(0,str(runtime/'pingpang'))
        from core.dataset import load_manifest
        from core.decoder import decode_video
        clips=load_manifest(input_root/'manifest.json')
        decode=[]
        for meta in clips:
            count=0
            try:
                for fid,rgb in decode_video(meta,input_root,options.decoder):
                    assert fid == count and rgb.shape == (meta.height,meta.width,3)
                    count+=1
            except Exception as error:
                decode.append(dict(video_id=meta.video_id,status='failed',frames=count,
                                   expected=meta.n_frames,error=repr(error)))
                save(out/'native_decode_preflight.json',decode)
                raise
            decode.append(dict(video_id=meta.video_id,status='ok',frames=count,expected=meta.n_frames))
            save(out/'native_decode_preflight.json',decode)
        assert len(clips)==15 and sum(r['frames'] for r in decode)==3133
        # Materialize L from the sealed G1 assets + exactly three original sources.
        parent=out/'parent_runtime/participant'
        for r in parent_rows:
            override=exp/'versions/v001/parent_sources'/r['path']
            src=override if override.is_file() else runtime/r['path']
            assert sha(src)==r['sha256']
            dst=parent/r['path']
            dst.parent.mkdir(parents=True,exist_ok=True)
            if src.suffix in ('.pt','.pth','.onnx','.npz'):
                try: os.link(src,dst)
                except OSError: shutil.copyfile(src,dst)
            else: shutil.copyfile(src,dst)
        verify(parent,parent_rows)
        arms=[('C0',parent,'participant.official_reference:Solution'),
              ('L',parent,'participant.static_revisit_v001.solution:Solution'),
              ('G1',runtime,'participant.generalization_geometry_v001.solution:Solution')]
        cache_seed=None
        for name,project,entry in arms:
            target=out/name
            target.mkdir()
            if cache_seed is not None and cache_seed.exists():
                shutil.copytree(cache_seed,target/'trt_cache')
            call([sys.executable,str(project/'pingpang/run.py'),'--input',str(input_root),
                  '--output',str(target),'--solution',entry,'--decoder',options.decoder],name+'_official_run',
                 cwd=project/'pingpang')
            status=read(target/'run_status.json')
            assert status['status']=='ok' and status['totals']['ok']==15 and status['totals']['frames']==3133
            receipt['arms'].append(dict(name=name,entry=entry,status_path=str(target/'run_status.json'),
                totals=status['totals'],timing=status.get('timing'),performance=status.get('performance'),
                predictions_sha256=sha(target/'predictions.jsonl')))
            if name=='C0': cache_seed=target/'trt_cache'
            verify(runtime,manifest)
            verify(parent,parent_rows)
        # Identical model files/encoded videos alone do not establish identical
        # detections. Retain this gate before attributing L/G1 changes to G1.
        same_stream=[]
        for r in frozen['files']:
            cid=r['clip_id']
            old_d=read(out/'L/diagnostics'/f'{cid}_events.json')
            new_d=read(out/'G1/diagnostics'/f'{cid}_events.json')
            old_raw,new_raw=old_d['raw_detections'],new_d['raw_detections']
            same_stream.append(dict(video_id=cid,raw_detection_rows=len(old_raw),
                exact_equal=old_raw==new_raw,
                table_box_prior_exact=old_d['e06']['prior']==new_d['e06']['prior'],
                table_reference_predictions_exact=old_d['automatic_z']['reference_review']==
                                                  new_d['automatic_z']['reference_review']))
        save(out/'same_detection_stream.json',same_stream)
        receipt['same_detection_stream_L_G1']=all(r['exact_equal'] for r in same_stream)
        receipt['algorithm_contribution_identifiable']=all(r['exact_equal'] and
            r['table_box_prior_exact'] and r['table_reference_predictions_exact'] for r in same_stream)
        receipt['status']='completed'
    except BaseException as error:
        receipt['status']='failed'
        receipt['error']=repr(error)
        (out/'exception.txt').write_text(traceback.format_exc())
        raise
    finally:
        receipt['finished_at']=datetime.now(timezone.utc).isoformat()
        save(out/'batch_status.json',receipt)


if __name__=='__main__':
    main()
