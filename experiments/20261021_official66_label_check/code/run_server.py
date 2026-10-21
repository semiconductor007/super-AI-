"""Original official model on the existing 66-video canonical evaluation input."""
from pathlib import Path
import hashlib,io,json,os,sys,time,subprocess,zipfile
from datetime import datetime,timezone,timedelta
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261021_official66_label_check';RUNTIME=EXP/'versions/official/participant';TASK=RUNTIME/'pingpang'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def verify():
 p=read(EXP/'protocol.json')
 for r in p['runtime_files']:assert sha(RUNTIME/r['path'])==r['sha256'],r['path']
 for name,h in p['code_sha256'].items():assert sha(EXP/name)==h,name
 assert sha(EXP/'prepared/inputs.json')==p['input_sha256']
def main():
 verify();out=EXP/'runs/evaluation_v001';out.mkdir(parents=True,exist_ok=False)
 state=dict(status='running',started_at=now(),pid=os.getpid(),completed_videos=0,completed_segments=0,training_runs=0,competition_fps=None);save(out/'run_status.json',state)
 outputs=[];segments=[]
 try:
  import av,numpy as np,cv2,torch
  cv2.setNumThreads(1);torch.set_num_threads(4)
  sys.path.insert(0,str(TASK))
  from core.types import RunContext,VideoMeta
  from participant.solution import Solution
  gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True);assert gpu.returncode==0 and not gpu.stdout.strip(),gpu.stdout
  for task in ['pingpang','basketball']:
   for cmd,name in [(['integrity.py','--verify'],'integrity'),(['scripts/check_env.py'],'env')]:
    p=subprocess.run([sys.executable,*cmd],cwd=RUNTIME/task,capture_output=True,text=True);(out/(task+'_'+name+'.log')).write_text(p.stdout+p.stderr);assert p.returncode==0
  cache=ROOT/'experiments/20261020_three_tracks_integration_codex_v001/runs/full_v002_reverse/threeclass/trt_cache';assert list(cache.rglob('*.engine'));(out/'trt_cache').symlink_to(cache,target_is_directory=True)
  context=RunContext(str(ROOT),str(out),'cpu');solution=Solution();solution.prepare(context)
  save(out/'identity.json',dict(protocol_sha256=sha(EXP/'protocol.json'),entry='participant.solution:Solution',solution_info=context.info,solution_sha256=sha(TASK/'participant/solution.py'),engine_hashes={p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')},sampling='Same canonical evaluation input as existing candidate; not official FPS'))
  data=read(EXP/'prepared/inputs.json');archives=[ROOT/'datasets/pp_train_data.zip',ROOT/'pp_train_data.zip'];archive=next((p for p in archives if p.exists()),None)
  for video in data['videos']:
   started=time.perf_counter();vid=video['video_id'];native=next((p for p in [ROOT/video['video_path'],ROOT/'datasets'/video['video_path']] if p.exists()),None)
   if native:b=native.read_bytes()
   else:
    assert archive is not None
    with zipfile.ZipFile(archive) as z:b=z.read(video['video_path'])
   assert hashlib.sha256(b).hexdigest()==video['video_sha256'];wanted={}
   for s,frames in enumerate(video['continuous_segments']):
    for f in frames:wanted.setdefault(video['mapping'][f]['native_frame_id'],[]).append((s,f))
   active=None;pts=[]
   with av.open(io.BytesIO(b)) as container:
    stream=container.streams.video[0];stream.thread_count=2;assert (stream.width,stream.height)==(video['width'],video['height'])
    for native_id,frame in enumerate(container.decode(stream)):
     assert frame.pts is not None;pts.append(float(frame.pts*frame.time_base));assignments=wanted.get(native_id,[])
     if not assignments:continue
     rgb=cv2.resize(frame.to_ndarray(format='rgb24'),(1920,1080),interpolation=cv2.INTER_LINEAR)
     for s,f in assignments:
      fs=video['continuous_segments'][s];sid=vid+'__s'+str(s).zfill(3);local=f-fs[0]
      if active!=s:
       assert active is None;meta=VideoMeta(sid,video['video_path'],'evaluation',25,1920,1080,len(fs));solution.reset(meta);active=s;processed=0;count=0
      assert local==processed
      emitted=solution.process_frame(rgb,dict(video_id=sid,frame_id=local,pts=local/25,width=1920,height=1080));rows=[dict(video_id=sid,**p.to_dict()) for p in emitted];outputs.extend(rows);count+=len(rows);processed+=1
      if f==fs[-1]:
       rows=[dict(video_id=sid,**p.to_dict()) for p in solution.finish_video(meta)];outputs.extend(rows);count+=len(rows)
       segments.append(dict(video_id=vid,segment_id=sid,canonical_offset=fs[0],frames=len(fs),outputs=count));active=None;state['completed_segments']=len(segments)
    assert active is None and len(pts)==video['native_frames'] and np.allclose(pts,video['native_times'],atol=1e-7,rtol=0)
   torch.cuda.synchronize();state['completed_videos']+=1;state['last_video_seconds']=time.perf_counter()-started;save(out/'run_status.json',state);print(now(),vid,state['completed_videos'],flush=True)
  (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in outputs));save(out/'segments.json',segments);verify()
  save(out/'seal.json',dict(protocol_sha256=sha(EXP/'protocol.json'),prediction_sha256=sha(out/'predictions.jsonl'),sealed_at=now(),labels_consulted=False))
  state.update(status='ok',exit_code=0,finished_at=now(),frames=sum(s['frames'] for s in segments))
 except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
 finally:save(out/'run_status.json',state);(out/'exit_code.txt').write_text(str(state.get('exit_code',1))+'\n')
if __name__=='__main__':main()
