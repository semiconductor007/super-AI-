"""Prediction-hidden contact sheets from frozen midpoint windows.

Native frame IDs are derived from presentation timestamps, not decoder counts.
All 25FPS source frames, including one-frame boundary context, are retained.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
PLAN=ROOT/'experiments/20261008_evaluation_recovery/review_plan.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames(path, frame_ids, fps):
    import av
    needed=set(frame_ids)
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        stream.thread_type='AUTO';stream.thread_count=4
        container.seek(int(Fraction(min(needed),fps)/stream.time_base),stream=stream)
        for frame in container.decode(stream):
            fid=round(Fraction(frame.pts)*frame.time_base*fps)
            if fid in needed:
                yield fid,frame.to_image()
                needed.remove(fid)
            if not needed:break
    if needed:raise ValueError('Missing decoded frames: '+str(sorted(needed)))


def main():
    from PIL import Image, ImageDraw
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['contexts','sheets','detail'],required=True)
    ap.add_argument('--test',type=int)
    ap.add_argument('--start',type=int)
    ap.add_argument('--end',type=int)
    ap.add_argument('--crop',type=int,nargs=4)
    a=ap.parse_args()
    rows=json.loads(PLAN.read_text(encoding='utf-8'))['windows']
    out=EXP/'runs'/'review_v1';out.mkdir(parents=True,exist_ok=True)
    if a.mode=='contexts':
        mosaic=Image.new('RGB',(1920,1680),'white');draw=ImageDraw.Draw(mosaic)
        for i,row in enumerate(rows):
            fid=row['target_frame_range'][0]
            im=next(frames(ROOT/row['prepared_media'],[fid],25))[1]
            x=(i%2)*960;y=(i//2)*560
            mosaic.paste(im.resize((960,540)),(x,y+20))
            draw.text((x+8,y+3),f'{row["video_id"]}: {fid/25}s',fill='black')
        dest=out/'contexts.jpg'
        if dest.exists():raise FileExistsError(dest)
        mosaic.save(dest,quality=95)
        print(dest)
        return
    row=next(r for r in rows if r['video_id']==f'opentt_test{a.test}_25fps')
    if a.mode=='detail':
        path=ROOT/f'datasets/openttgames/test_{a.test}/test_{a.test}.mp4'
        fps=120;ids=list(range(a.start,a.end+1));crop=a.crop
        stem=f'test{a.test}_native{a.start}_{a.end}'
    else:
        path=ROOT/row['prepared_media'];fps=25
        left,right=row['target_frame_range'];ids=list(range(left-1,right+1));crop=a.crop
        stem=f'test{a.test}_full'
    if not crop:raise ValueError('A fixed whole-table crop is required')
    width,height=crop[2]-crop[0],crop[3]-crop[1]
    tw=480;th=round(height*tw/width);per_sheet=24;cols=4
    evidence=[];sheet=None
    for count,(fid,im) in enumerate(frames(path,ids,fps)):
        local=count%per_sheet
        if local==0:
            sheet=Image.new('RGB',(tw*cols,(th+24)*6+30),'white');draw=ImageDraw.Draw(sheet)
            draw.text((5,5),f'{stem}; {fps}FPS; fixed crop {crop}; no predictions/labels',fill='black')
        x=(local%cols)*tw;y=30+(local//cols)*(th+24)
        draw.text((x+5,y+4),f'{fid}  {fid/fps:.4f}s',fill='black')
        sheet.paste(im.crop(crop).resize((tw,th)),(x,y+24))
        if local==per_sheet-1 or count==len(ids)-1:
            dest=out/f'{stem}_readable_{count//per_sheet:02}.jpg'
            if dest.exists():raise FileExistsError(dest)
            sheet.save(dest,quality=97)
            evidence.append(dict(path=str(dest.relative_to(ROOT)),sha256=sha(dest),
                frames=ids[count-local:count+1]))
    receipt=out/f'{stem}_readable_extraction.json'
    with receipt.open('xb') as f:
        f.write((json.dumps(dict(media=str(path.relative_to(ROOT)),media_sha256=sha(path),
            crop=crop,fps=fps,source_frames=ids,model_outputs_hidden=True,plan_sha256=sha(PLAN),
            helper_sha256=sha(Path(__file__)),sheets=evidence),indent=2)+'\n').encode())
    print(json.dumps(dict(images=len(evidence),frames=len(ids),receipt=str(receipt))))


if __name__=='__main__':main()
