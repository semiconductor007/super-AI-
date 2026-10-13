"""Post-score visual evidence; does not alter any prediction or threshold."""
import hashlib,json
from pathlib import Path
import cv2
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=EXP/'analysis/review_v1';out.mkdir(parents=True,exist_ok=False)
    changes=json.loads((EXP/'runs/fixed_v001/changes.json').read_text(encoding='utf-8'))
    old=ROOT/'experiments/20261013_e06_geometry_opportunity/runs/image_only_v1'
    identity=json.loads((old/'input_identity.json').read_text(encoding='utf-8'))
    hashes={r['video_id']:r['video_sha256'] for r in identity['videos']}
    records=[];groups={'TP':[],'FP':[]}
    for change in changes:
        vid=change['video_id'];events=change['added_points']
        if not events:continue
        video=old/f'{vid}.mp4';assert sha(video)==hashes[vid]
        trackpath=ROOT/f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'
        track={r['frame_id']:r for r in map(json.loads,trackpath.read_text(encoding='utf-8').splitlines())}
        requested={p['frame_id']+d for p in events for d in (-1,0,1)};frames={};cap=cv2.VideoCapture(str(video));f=-1
        while True:
            ok,frame=cap.read()
            if not ok:break
            f+=1
            if f in requested:frames[f]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        cap.release();assert set(frames)==requested
        for event in events:
            fid=event['frame_id'];sheet=Image.new('RGB',(1920,395),'#202020');draw=ImageDraw.Draw(sheet)
            for i,d in enumerate((-1,0,1)):
                k=fid+d;im=Image.fromarray(frames[k]).resize((640,360));pd=ImageDraw.Draw(im)
                t=track[k]
                if t['visible']:
                    x,y=t['x']/3,t['y']/3;pd.ellipse((x-5,y-5,x+5,y+5),outline='yellow',width=2)
                if d==0:
                    x,y=event['x']/3,event['y']/3;pd.ellipse((x-9,y-9,x+9,y+9),outline='red',width=2)
                sheet.paste(im,(i*640,35));draw.text((i*640+6,10),f'{vid} f{k}; added f{fid}; {event["before_filter_kind"]}; kept={event["retained"]}',fill='white')
            name=f'{vid}_f{fid}.png';sheet.save(out/name);groups[event['before_filter_kind']].append(sheet)
            records.append(dict(video_id=vid,**event,evidence=name,video_sha256=sha(video),frames=[fid-1,fid,fid+1],physical_class='UNKNOWN: image review required'))
    for kind,sheets in groups.items():
        for start in range(0,len(sheets),5):
            batch=sheets[start:start+5];canvas=Image.new('RGB',(1920,395*len(batch)))
            for j,sheet in enumerate(batch):canvas.paste(sheet,(0,j*395))
            canvas.save(out/f'{kind}_{start//5}.png')
    result=dict(predictions_changed=False,GT_changed=False,rows=records,script_sha256=sha(Path(__file__)))
    (out/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(f'Prepared {len(records)} original-video triplets for post-score review')
if __name__=='__main__':main()
