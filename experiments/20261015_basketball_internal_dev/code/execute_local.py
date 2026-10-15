"""Local CPU session config and detection capture; competition files unchanged."""
import os, pathlib, runpy, sys, json, time
import onnxruntime as ort
task_root=pathlib.Path(os.environ['BB_TASK_ROOT']).resolve()
sys.path.insert(0,str(task_root))
threads=int(os.environ.get('BB_ORT_THREADS','4'))
original_session=ort.InferenceSession
def session(*args,**kwargs):
    if len(args)>1 or kwargs.get('sess_options') is not None:
        raise RuntimeError('Unexpected explicit session options')
    options=ort.SessionOptions(); options.intra_op_num_threads=threads
    return original_session(*args,sess_options=options,**kwargs)
ort.InferenceSession=session

from participant.bb_bytetrack_v1.solution import Solution
original_process=Solution.process_frame
cache=pathlib.Path(os.environ['BB_DETECTION_CACHE']).open('x',encoding='utf-8')
completed=0
started=time.perf_counter()
def process(self,frame,meta):
    global completed
    detect=self.det.detect; captured=[]
    def capture(image):
        dets=detect(image); captured.append(dets.copy()); return dets
    self.det.detect=capture
    try:
        result=original_process(self,frame,meta)
    finally:
        self.det.detect=detect
    assert len(captured)==1
    dets=captured[0]
    cache.write(json.dumps({'video_id':meta['video_id'],'frame_id':meta['frame_id'],
        'width':frame.shape[1],'height':frame.shape[0],'dtype':str(dets.dtype),'detections':dets.tolist()},ensure_ascii=False)+'\n')
    completed+=1
    if completed%150==0:
        cache.flush()
        print('PROGRESS',completed,meta['video_id'],meta['frame_id'],round(time.perf_counter()-started,1),'sec',flush=True)
    return result
Solution.process_frame=process
entry=task_root/'run.py'; sys.argv=[str(entry),*sys.argv[1:]]
print('Local ORT intra_op_num_threads=',threads,'; detection capture included in timing',flush=True)
try:
    runpy.run_path(str(entry),run_name='__main__')
finally:
    cache.close()
