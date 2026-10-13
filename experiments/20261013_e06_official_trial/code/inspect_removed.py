"""Render fixed post-hoc false-event samples; never changes predictions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import av
from PIL import Image,ImageDraw

CASES=[('v000001', 105), ('v000010', 96), ('v000010', 107), ('v000037', 78), ('v000037', 90), ('v000038', 146), ('v000085', 77), ('v000085', 202), ('v000106', 128), ('v000106', 164)]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True)
    ap.add_argument('--video-zip',type=Path)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args();root=args.data_root
    exp=Path(__file__).resolve().parents[1]
    out=args.output or exp/'analysis/visual_review';out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((root/'participant/pingpang/public_data/manifest.json').read_text(encoding='utf8'))['videos']
    protocol=json.loads((root/'experiments/20261008_detector_foundation/protocol_v2.json').read_text(encoding='utf8'))
    rows=[]
    for vid,target in CASES:
        m=next(m for m in manifest if m['video_id']==vid)
        rel='participant/pingpang/public_data/'+m['path'];video=root/rel
        if video.exists():
            data=video.read_bytes();origin=str(video)
        elif args.video_zip:
            with zipfile.ZipFile(args.video_zip) as z:data=z.read('public_data/'+m['path'])
            origin=str(args.video_zip)+'::public_data/'+m['path']
        else:raise FileNotFoundError(video)
        identity=hashlib.sha256(data).hexdigest()
        assert identity==protocol['actual_server_input_hashes'][rel]
        track=[json.loads(s) for s in (root/f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl').read_text(encoding='utf8').splitlines()]
        ids=list(range(max(0,target-2),min(m['n_frames'],target+3)))
        images={}
        with av.open(io.BytesIO(data)) as container:
            for fid,frame in enumerate(container.decode(video=0)):
                if fid in ids:images[fid]=frame.to_image()
                if fid>=ids[-1]:break
        assert len(images)==len(ids)
        canvas=Image.new('RGB',(480*len(ids),310),'#202020');draw=ImageDraw.Draw(canvas)
        for j,fid in enumerate(ids):
            im=images[fid].resize((480,270));canvas.paste(im,(j*480,30))
            p=track[fid]
            if p['visible']:
                x=j*480+p['x']/4;y=30+p['y']/4
                draw.line((x-8,y,x+8,y),fill='red',width=2)
                draw.line((x,y-8,x,y+8),fill='red',width=2)
            draw.text((j*480+8,8),f'{vid} frame{fid} conf={p["confidence"]:.3f}',fill='white')
            if fid==target:draw.rectangle((j*480,29,(j+1)*480-1,301),outline='yellow',width=3)
        name=f'{vid}_f{target}.png';canvas.save(out/name)
        rows.append(dict(video_id=vid,prediction_frame=target,frames=ids,image=name,
                         original_video_sha256=identity,video_origin=origin,meaning='red cross is official cached detection, yellow border selected event'))
    (out/'cases.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':main()
