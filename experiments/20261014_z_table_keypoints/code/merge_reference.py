"""Combine interrupted and resumed image probes without new model inference."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone,timedelta
E=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args()
 old=E/'runs/public_reference_v001';new=E/'runs/public_reference_remaining_v001';out=E/'runs/public_reference_combined_v001';out.mkdir(exist_ok=False)
 pause=read(E/'analysis/pause_receipt.json');summary=read(new/'summary.json');state=read(new/'run_status.json');assert state['status']=='ok' and summary['case_count']==20
 assert summary['protocol_sha256']==sha(E/'protocol.json')==read(E/'analysis/fixed_samples_summary.json')['protocol_sha256']
 manifest=read(a.workspace/'experiments/z坐标相关处理汇总-张恒涛10.14/reproduce/height/manifest.json')['videos']
 records={};origins={};old_unchanged=0
 for name,digest in pause['records'].items():
  p=old/name;assert sha(p)==digest;v=read(p);records[v['image_id']]=v;origins[v['image_id']]=dict(path=str(p),sha256=sha(p));old_unchanged+=1
 for p in sorted(new.glob('v*_f*.json')):
  v=read(p);assert v['image_id'] not in records;records[v['image_id']]=v;origins[v['image_id']]=dict(path=str(p),sha256=sha(p))
 assert len(records)==75 and old_unchanged==55
 selected=[];coverage=[];cards=[];reference_cards=[]
 from PIL import Image,ImageDraw
 for m in manifest:
  vid=m['video_id'];frames=[m['n_frames']//2,m['n_frames']//4,3*m['n_frames']//4,0,m['n_frames']-1];cases=[]
  for order,f in enumerate(frames):
   name=vid+f'_f{f:04d}';r=records[name];assert r['source']['reference_order']==order and r['source']['frame_id']==f
   cases.append(r);overlay=Path(origins[name]['path']).with_name(name+'_overlay.jpg');assert overlay.is_file();cards.append(Image.open(overlay).convert('RGB'))
  passing=[r for r in cases if r['geometry']['usable']];chosen=passing[0] if passing else None
  coverage.append(dict(video_id=vid,angle=m['angle'],supported=chosen is not None,selected_frame=chosen['source']['frame_id'] if chosen else None,usable_reference_frames=[r['source']['frame_id'] for r in passing],reasons=dict(Counter(r['geometry']['reason'] for r in cases))))
  if chosen:selected.append(dict(video_id=vid,frame_id=chosen['source']['frame_id'],image_id=chosen['image_id'],table_xy_px=chosen['keypoints_xy'],visibility=chosen['visibility'],geometry=chosen['geometry'],source=chosen['source']))
  shown=chosen or cases[0];path=Path(origins[shown['image_id']]['path']).with_name(shown['image_id']+'_overlay.jpg');reference_cards.append(Image.open(path).convert('RGB'))
 allpoints=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol_sha256=sha(E/'protocol.json'),checkpoint_sha256=summary['checkpoint_sha256'],source_records=origins,cases=list(records.values()),selected=selected,selection_rule='first fixed-order geometry-supported model result; no GT, no manual fill')
 dump(out/'all_results.json',allpoints)
 def grid(images,path):
  canvas=Image.new('RGB',(1920,392*((len(images)+2)//3)),'#202020')
  for i,im in enumerate(images):canvas.paste(im,(i%3*640,i//3*392))
  canvas.save(path)
 grid(reference_cards,out/'selected_or_first_overview.jpg')
 for i in range(0,len(cards),15):grid(cards[i:i+15],out/f'all_reference_overview_{i//15:02d}.jpg')
 report=dict(checked_at=allpoints['created_at'],images=75,old_records_unchanged=55,new_forwards=20,total_fixed_and_public_image_forwards=88,protocol_sha256=sha(E/'protocol.json'),checkpoint_sha256=summary['checkpoint_sha256'],supported_videos=len(selected),unknown_videos=len(manifest)-len(selected),geometry_counts=dict(Counter(r['geometry']['reason'] for r in records.values())),per_video=coverage,full_inference_FPS=None,event_scoring=False,manual_points_used_as_model_input=False,training154_read=False,server_access=False,combined_result_path=str(out/'all_results.json'),combined_result_sha256=sha(out/'all_results.json'))
 dump(E/'analysis/public_reference_coverage.json',report);dump(out/'run_status.json',dict(status='ok',kind='merge_and_render_only',new_network_forwards=0,completed_at=allpoints['created_at']))
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
