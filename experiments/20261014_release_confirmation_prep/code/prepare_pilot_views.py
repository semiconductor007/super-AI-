"""Blind imagery for label feasibility; no model output or author ball labels."""
import argparse,hashlib,json,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--media-deps',type=Path,required=True);ap.add_argument('--run',required=True);a=ap.parse_args()
 sys.path.insert(0,str(a.media_deps));import av
 from PIL import Image,ImageDraw
 exp=a.workspace/'experiments/20261014_release_confirmation_prep';src=exp/'runs/source_previews_v001';out=exp/'runs'/a.run;out.mkdir(exist_ok=False)
 previous=json.loads((src/'receipt.json').read_text(encoding='utf-8'))
 lock={'frozen_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'scope':'5-second source previews, material/label feasibility only; not 8-second confirmation or model-selection data','selection':'match3 and match4: different visually identified events from previous fixed numeric previews, native30/50fps pair; no candidate predictions or author event labels used','clips':['match3','match4'],'confirmation_protocol_changed':False,'model_comparison_allowed':False,'source_identity_not_final':True}
 (out/'pilot_lock.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 receipts=[]
 for mid in lock['clips']:
  r=next(r for r in previous['records'] if r['match_id']==mid);video=src/Path(r['video_file_path']).name;assert sha(video)==r['sha256']
  folder=out/mid;folder.mkdir();native=folder/'native';native.mkdir()
  con=av.open(str(video));frames=[];times=[]
  for i,f in enumerate(con.decode(video=0)):
   im=f.to_image();p=native/f'{i:04d}.jpg';im.save(p,quality=96);frames.append(im);times.append(float(f.pts*f.time_base))
  con.close();assert len(frames)==r['decoded_frames']
  crop=(480,260,1920,980) if mid=='match3' else (450,260,1470,880)
  sheets=[]
  for start in range(0,len(frames),12):
   canvas=Image.new('RGB',(4*600,3*325),(250,250,250));dr=ImageDraw.Draw(canvas)
   for j in range(12):
    fid=start+j
    if fid>=len(frames):break
    x=(j%4)*600;y=(j//4)*325;im=frames[fid].crop(crop);im.thumbnail((600,300));canvas.paste(im,(x,y));dr.text((x+4,y+301),f'{mid} frame {fid} time {times[fid]:.5f}',fill='black')
   p=folder/f'sheet_{start:04d}.jpg';canvas.save(p,quality=96);sheets.append(dict(start=start,end=min(start+11,len(frames)-1),path=str(p.relative_to(out)),sha256=sha(p)))
  n_target=round(len(frames)/float(r['fps'])*25);mapping=[]
  for fid in range(n_target):
   t=fid/25;idx=min(range(len(times)),key=lambda j:(abs(times[j]-t),-times[j]))
   mapping.append(dict(target_frame_id=fid,target_time=t,native_frame_id=idx,native_time=times[idx],offset_seconds=times[idx]-t))
  (folder/'frame_map.json').write_text(json.dumps(mapping,indent=2)+'\n',encoding='utf-8',newline='\n')
  receipts.append(dict(match_id=mid,video_sha256=r['sha256'],native_frames=len(frames),native_fps=r['average_rate'],preview_seconds=r['video_length'],crop=crop,sheets=sheets,target_frames=n_target,frame_map_sha256=sha(folder/'frame_map.json')))
 result=dict(pilot_lock_sha256=sha(out/'pilot_lock.json'),clips=receipts,created_frames_not_reviewed=True,gt_created=False,predictions_loaded=False,model_forward_runs=0)
 (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n');print('Prepared',[(x['match_id'],x['native_frames'],len(x['sheets'])) for x in receipts])
if __name__=='__main__':main()
