"""Render every public video's frame 12 with existing automatic ROI only."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import av
from PIL import Image, ImageDraw


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--video-zip',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); root=a.data_root
    exp=Path(__file__).resolve().parents[1]
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    audit=read(exp/'analysis/table_audit.json')
    manifest=read(root/'participant/pingpang/public_data/manifest.json')['videos']
    hashes=read(root/'experiments/20261008_detector_foundation/protocol_v2.json')['actual_server_input_hashes']
    a.output.mkdir(parents=True,exist_ok=False)
    canvas=Image.new('RGB',(1440,1500),'#202020'); evidence=[]
    with zipfile.ZipFile(a.video_zip) as z:
        for i,m in enumerate(manifest):
            raw=z.read('public_data/'+m['path'])
            h=hashlib.sha256(raw).hexdigest()
            assert h==hashes['participant/pingpang/public_data/'+m['path']]
            with av.open(io.BytesIO(raw)) as container:
                for fid,f in enumerate(container.decode(video=0)):
                    if fid==12:
                        im=f.to_image().resize((480,270));break
                else:raise ValueError('frame12 missing')
            v=next(v for v in audit['videos'] if v['video_id']==m['video_id'])
            ox,oy=(i%3)*480,(i//3)*300
            canvas.paste(im,(ox,oy+30)); draw=ImageDraw.Draw(canvas)
            draw.text((ox+8,oy+8),m['video_id']+(' ROI' if v['bounds'] else ' NO ROI'),fill='white')
            if v['bounds']:
                x1,y1,x2,y2=v['bounds']
                draw.rectangle((ox+x1/4,oy+30+y1/4,ox+x2/4,oy+30+y2/4),outline='yellow',width=2)
            evidence.append(dict(video_id=m['video_id'],video_sha256=h,frame_id=12,bounds=v['bounds']))
    p=a.output/'public_regions.png';canvas.save(p)
    (a.output/'receipt.json').write_text(json.dumps(dict(videos=evidence,image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        limitation='Single-frame coarse visual review; not an independent table polygon annotation.'),indent=2)+'\n',encoding='utf8')
    print(p)


if __name__=='__main__':main()
