"""Verify actual packaged R2 detector+embedding entry against its completed cache regression."""
import argparse,hashlib,json,pathlib,sys
import av,cv2,onnxruntime as ort

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    original=ort.InferenceSession
    def session(*args,**kwargs):
        if kwargs.get('sess_options') is None:
            options=ort.SessionOptions(); options.intra_op_num_threads=4; kwargs['sess_options']=options
        return original(*args,**kwargs)
    ort.InferenceSession=session
    from core.types import VideoMeta,RunContext
    from participant.bb_reid_v1.solution import Solution as R1
    from participant.bb_reid_finetuned_v1.solution import Solution as R2
    assert R1.reset is R2.reset and R1.process_frame is R2.process_frame
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); v=manifest['videos'][0]
    expected=[]
    with a.predictions.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['video_id']==v['video_id'] and row['frame_id']==0: expected.append(row)
    sol=R2(); context=RunContext(str(a.input),str(a.output.parent/'runtime_smoke'),'cpu'); sol.prepare(context)
    with av.open(str((a.input/v['path']).resolve())) as video: rgb=next(video.decode(video=0)).to_ndarray(format='rgb24')
    for _ in range(2):
        sol.reset(VideoMeta.from_entry(v))
        observed=[{'video_id':v['video_id'],**r.to_dict()} for r in sol.process_frame(rgb,{'frame_id':0})]
        assert observed==expected,'Actual packaged model disagrees with completed cache regression'
    weight=a.task_root/'participant/weights/osnet_x0_25_basketball_v1.onnx'
    report={'actual_detector_and_trained_embedding':True,'same_association_lifecycle_as_R1':True,
        'first_frame_cache_parity':True,'reset_repeat_parity':True,'backend':context.info,
        'weight_sha256':sha(weight),'predictions_sha256':sha(a.predictions),'not_full_speed_or_all_frame_test':True,
        'runtime_sources':{str(p):sha(p) for p in (a.task_root/'participant/bb_reid_finetuned_v1').iterdir() if p.is_file()}}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','input','predictions','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
