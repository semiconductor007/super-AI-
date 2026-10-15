"""Normal detector+ReID prepare/reset/process and original integrity, no full FPS claim."""
import argparse, hashlib, json, pathlib, py_compile, subprocess, sys
import av, cv2, onnxruntime as ort

def main(a):
    cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    original=ort.InferenceSession
    def session(*args,**kwargs):
        if kwargs.get('sess_options') is None:
            options=ort.SessionOptions(); options.intra_op_num_threads=4; kwargs['sess_options']=options
        return original(*args,**kwargs)
    ort.InferenceSession=session
    from core.types import VideoMeta,RunContext
    from participant.bb_reid_v1.solution import Solution
    v=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))['videos'][0]
    with av.open(str((a.input/v['path']).resolve())) as video: image=next(video.decode(video=0)).to_ndarray(format='rgb24')
    expected=[json.loads(s) for s in (a.root/'runs/R_ReID_FTZ/R_ReID_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    expected=[r for r in expected if r['video_id']==v['video_id'] and r['frame_id']==0]
    solution=Solution(); context=RunContext(str(a.input),str(a.root/'reid_normal_smoke'),'cpu'); solution.prepare(context)
    def process():
        solution.reset(VideoMeta.from_entry(v))
        return [{'video_id':v['video_id'],**r.to_dict()} for r in solution.process_frame(image,{'frame_id':0})]
    assert process()==expected
    assert process()==expected
    report={'normal_detector_and_ReID_prepare_process':True,'first_frame_matches_complete_cached_run':True,
        'reset_repeat_exact':True,'backend':context.info,'not_full_FPS_measurement':True,'GPU_tested':False}
    for task in [a.task_root,a.task_root.parent/'pingpang']:
        result=subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],capture_output=True,text=True)
        assert result.returncode==0,result.stdout+result.stderr
        report[task.name+'_original_integrity']=result.stdout.strip()
    files=[*(pathlib.Path(__file__).parent).glob('*.py'),*(a.task_root/'participant/bb_reid_v1').glob('*.py')]
    for p in files: py_compile.compile(str(p),doraise=True)
    report['compiled_files']=len(files)
    report['current_runtime_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.task_root/'participant/bb_reid_v1').iterdir() if p.is_file()}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','input','root','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
