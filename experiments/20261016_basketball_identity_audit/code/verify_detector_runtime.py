"""Check normal candidate preparation, real inference and reset against a completed CPU regression."""
import argparse,hashlib,importlib,json,pathlib,sys
import av,cv2

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main(a):
    sys.path.insert(0,str(a.task_root.resolve())); cv2.setNumThreads(1)
    from core.types import RunContext,VideoMeta
    module,name=a.entry.split(':'); cls=getattr(importlib.import_module(module),name)
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); video=manifest['videos'][0]
    expected={f:[] for f in range(a.frames)}
    with a.predictions.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['video_id']==video['video_id'] and row['frame_id']<a.frames: expected[row['frame_id']].append(row)
    frames=[]
    with av.open(str((a.input/video['path']).resolve())) as source:
        for f,frame in enumerate(source.decode(video=0)):
            if f>=a.frames: break
            frames.append(frame.to_ndarray(format='rgb24'))
    assert len(frames)==a.frames
    sol=cls(); context=RunContext(str(a.input),str(a.output.parent/'candidate_runtime_smoke'),'cpu'); sol.prepare(context)
    assert context.info['backend']=='onnxruntime_cpu','This parity reference is for actual CPU inference'
    for repeat in range(2):
        sol.reset(VideoMeta.from_entry(video))
        for f,frame in enumerate(frames):
            observed=[{'video_id':video['video_id'],**t.to_dict()} for t in sol.process_frame(frame,{'frame_id':f})]
            assert observed==expected[f],('Normal runtime/cache mismatch',repeat,f)
    report={'entrypoint':a.entry,'video_id':video['video_id'],'actual_inference_frames':a.frames*2,
        'CPU_exact_cache_parity':True,'reset_repeat_parity':True,'backend':context.info,
        'predictions_sha256':sha(a.predictions),'not_full_speed_or_all_frame_runtime_test':True,'holdout_used':False}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','predictions','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--entry',required=True); p.add_argument('--frames',type=int,default=20)
    main(p.parse_args())
