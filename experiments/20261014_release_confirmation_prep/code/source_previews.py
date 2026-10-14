"""Fixed-order source previews; not the scored confirmation set or event GT."""
import argparse,concurrent.futures,hashlib,json,sys,time,urllib.request
from datetime import datetime,timedelta,timezone
from pathlib import Path
from urllib.parse import urlsplit

REV='85157ca21faa2abca96d837dd2b963738029bcc8'
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run',required=True);ap.add_argument('--media-deps',type=Path,required=True);a=ap.parse_args()
 sys.path.insert(0,str(a.media_deps));import av
 from PIL import Image,ImageDraw
 exp=a.workspace/'experiments/20261014_release_confirmation_prep';out=exp/'runs'/a.run;out.mkdir(parents=True,exist_ok=False)
 meta=exp/'runs/racketvision_metadata_v001/annotations__dataset_info.json'
 assert digest(meta)=='c79f8b2575ac6b4d359867030a05b2bf9d6dd7c6dc7ab4145152bfed949cccfa'
 clips=[c for c in json.loads(meta.read_text(encoding='utf-8'))['clips'] if c['sport']=='tabletennis']
 chosen=[]
 for i in range(1,7):
  c=sorted([c for c in clips if c['match_id']==f'match{i}'],key=lambda c:int(c['round_id']))[0]
  chosen.append({k:c[k] for k in ('match_id','round_id','video_file_path','fps','frame_number','video_length','width','height')})
 lock=dict(frozen_at=now(),selection='first numeric rally of match1..6, before imagery/predictions; source qualification previews only',dataset_revision=REV,metadata_sha256=digest(meta),clips=chosen,inference_allowed=False,confirmation_clip_duration_changed=False)
 dump(out/'selection_lock.json',lock)
 base=f'https://huggingface.co/datasets/linfeng302/RacketVision/resolve/{REV}/'
 def fetch(c):
  start=now();path=out/Path(c['video_file_path']).name;partial=path.with_suffix('.mp4.partial')
  try:
   with urllib.request.urlopen(urllib.request.Request(base+c['video_file_path'],headers={'User-Agent':'competition-source-qualification'}),timeout=30) as r,partial.open('xb') as f:
    count=0
    while block:=r.read(1024*1024):
     count+=len(block)
     if count>32*1024*1024:raise ValueError('preview size cap exceeded')
     f.write(block)
    host=urlsplit(r.url).netloc;linked=r.headers.get('x-linked-etag')
   partial.rename(path)
   print('Downloaded',path.name,count,'bytes',flush=True)
   return dict(**c,started_at=start,finished_at=now(),bytes=count,sha256=digest(path),resolved_host=host,linked_etag=linked,status='downloaded')
  except Exception as e:
   print('Download failed',path.name,type(e).__name__,str(e)[:150],flush=True)
   return dict(**c,started_at=start,finished_at=now(),status='failed',error=type(e).__name__+': '+str(e))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,chosen))
 dump(out/'acquisition.json',records)
 canvas=Image.new('RGB',(3*640,2*380),(245,245,245));draw=ImageDraw.Draw(canvas)
 for i,r in enumerate(records):
  if r['status']!='downloaded':continue
  path=out/Path(r['video_file_path']).name
  try:
   con=av.open(str(path));st=con.streams.video[0];samples=[];pts=[];hashes=[];n=0
   targets={0,r['frame_number']//2,r['frame_number']-1}
   native=out/(r['match_id']+'_frames');native.mkdir()
   for f in con.decode(st):
    pts.append(float(f.pts*f.time_base));hashes.append(hashlib.sha256(f.to_ndarray(format='rgb24').tobytes()).hexdigest())
    if n in targets:
     im=f.to_image();p=native/f'{n:04d}.jpg';im.save(p,quality=95);samples.append(dict(frame=n,pts=pts[-1],path=str(p.relative_to(out)),sha256=digest(p)))
     if n==r['frame_number']//2:
      x=(i%3)*640;y=(i//3)*380;canvas.paste(im.resize((640,360)),(x,y));draw.text((x+5,y+363),r['match_id']+' '+str(st.width)+'x'+str(st.height)+' '+str(st.average_rate),fill=(0,0,0))
    n+=1
   con.close()
   r.update(decoded_frames=n,actual_width=st.width,actual_height=st.height,average_rate=str(st.average_rate),samples=samples,
            strictly_increasing_pts=all(b>a for a,b in zip(pts,pts[1:])),pts_first=pts[0],pts_last=pts[-1],adjacent_duplicate_rgb_frames=sum(a==b for a,b in zip(hashes,hashes[1:])))
   assert n==r['frame_number'] and (st.width,st.height)==(1920,1080)
   r['status']='decoded'
  except Exception as e:r.update(status='decode_failed',error=type(e).__name__+': '+str(e))
 canvas.save(out/'source_overview.jpg',quality=95)
 dump(out/'receipt.json',dict(finished_at=now(),selection_sha256=digest(out/'selection_lock.json'),records=records,overview_sha256=digest(out/'source_overview.jpg'),predictions_loaded=False,model_forward_runs=0,event_annotations_created=0))
 print('Completed preview qualification decoding; see receipt.json',flush=True)
if __name__=='__main__':main()
