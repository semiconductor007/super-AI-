"""Same actual GPU heat to full and early-exit decoders; separate from FPS."""
import argparse,hashlib,importlib,json,sys,time,types
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_bytes((json.dumps(v,indent=2)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
 e=a.workspace/'experiments/20261015_z_auto_trial';v=e/'versions/v006';pkg=types.ModuleType('profile_v006');pkg.__path__=[str(v/'participant/pingpang/participant/z_auto_v001')];sys.modules[pkg.__name__]=pkg
 m=importlib.import_module(pkg.__name__+'.models');ref=importlib.import_module(pkg.__name__+'.reference_decode')
 import cv2,numpy as np,torch
 cv2.setNumThreads(1);torch.set_num_threads(4);device='cuda:1' if torch.cuda.device_count()>1 else 'cuda:0';table=m.TableModel(device)
 videos=read(a.workspace/'participant/pingpang/public_data/manifest.json')['videos'];identities=read(e/'server_input_manifest.json')['files'];rows=[]
 for entry in videos:
  vid=entry['video_id'];path=a.workspace/'participant/pingpang/public_data'/entry['path'];assert sha(path)==identities[entry['path']]
  # Fixed prior actual request frames, not GT or a new selection search.
  requests=[x['frame_id'] for x in read(e/'analysis/preserving_profile_requests.json')['videos'][vid]];images={};cap=cv2.VideoCapture(str(path));f=0
  while True:
   ok,bgr=cap.read()
   if not ok:break
   if f in requests:images[f]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
   f+=1
  cap.release();assert f==entry['n_frames'] and set(images)==set(requests)
  for frame in requests:
   rgb=images[frame];h,w=rgb.shape[:2];t=time.perf_counter();x=(cv2.resize(rgb,table.resolution)/255.-[.485,.456,.406])/[.229,.224,.225];x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None];prep=time.perf_counter()-t
   torch.cuda.synchronize(device);t=time.perf_counter();x=x.to(device);torch.cuda.synchronize(device);h2d=time.perf_counter()-t
   t=time.perf_counter()
   with torch.inference_mode():gpu=table.model(x)
   torch.cuda.synchronize(device);network=time.perf_counter()-t;t=time.perf_counter();heat=gpu.cpu();d2h=time.perf_counter()-t;t=time.perf_counter();assert torch.isfinite(heat).all();finite=time.perf_counter()-t
   try:
    t=time.perf_counter();gold=table.decode(heat,w,h)[0];old_sec=time.perf_counter()-t;visible=heat.flatten(2).amax(2)[0].numpy()>=.1;old_quality=ref.quality(gold[:,:2],visible,w,h)
    t=time.perf_counter();new=ref.decode_reference(heat,table.decode,w,h);new_sec=time.perf_counter()-t
    assert new['geometry']==old_quality and new['visibility']==visible.astype(int).tolist()
    ids=new['decode']['decoded_point_ids'];assert np.array_equal(np.array([new['keypoints_xy'][i] for i in ids]),gold[ids,:2])
    if old_quality['usable']:assert ids==list(range(13))
    row=dict(video_id=vid,frame_id=frame,heat_sha256=hashlib.sha256(heat.numpy().tobytes()).hexdigest(),old_keypoints=gold[:,:2].tolist(),new_reference=new,exact_used_coordinates_and_quality=True,stages=dict(cpu_preprocess_sec=prep,h2d_sync_sec=h2d,gpu_forward_sync_sec=network,d2h_sync_sec=d2h,finite_check_sec=finite,old_decode_sec=old_sec,new_decode_including_QC_sec=new_sec))
    rows.append(row);dump(a.output,dict(status='running',samples=rows))
   except BaseException:
    np.save(a.output.with_name(f'failed_{vid}_{frame}_heat.npy'),heat.numpy());raise
 result=dict(status='ok',scope='Instrumented CPU video decode and GPU table forward; same heat to both decoders; not complete GPU-decoder FPS',samples=rows,real_table_forwards=len(rows),event_GT_read=False,totals={k:sum(x['stages'][k] for x in rows) for k in rows[0]['stages']},avoided_point_fits=sum(len(x['new_reference']['decode']['skipped_point_ids']) for x in rows));assert len(rows)==47;dump(a.output,result);print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))

if __name__=='__main__':main()
