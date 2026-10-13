"""Prepare image-only geometry sheets, without reading event outputs or GT."""
import hashlib, io, json, zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]

def sha(data): return hashlib.sha256(data).hexdigest()
def dump(path,data): path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def main():
    out=EXP/'runs/image_only_v1';out.mkdir(parents=True,exist_ok=False)
    start=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    manifest_path=ROOT/'experiments/20261013_e06_official_trial/versions/v001/participant/pingpang/public_data/manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))['videos']
    hashes=json.loads((ROOT/'experiments/20261008_detector_foundation/protocol_v2.json').read_text(encoding='utf8'))['actual_server_input_hashes']
    archive=ROOT/'官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip'
    records=[]
    with zipfile.ZipFile(archive) as z:
        for m in manifest:
            rel='public_data/'+m['path'];data=z.read(rel)
            assert sha(data)==hashes['participant/pingpang/'+rel]
            ids=sorted(set([0,12,24,m['n_frames']//2,m['n_frames']-1]))
            canvas=Image.new('RGB',(1920,780),'#202020');draw=ImageDraw.Draw(canvas)
            frames={}
            video_path=out/f'{m["video_id"]}.mp4';video_path.write_bytes(data)
            cap=cv2.VideoCapture(str(video_path));fid=-1
            while True:
                ok,f=cap.read()
                if not ok:break
                fid+=1
                if fid in ids:
                    im=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));frames[fid]=im
                    im.save(out/f'{m["video_id"]}_f{fid}.jpg',quality=95)
            cap.release()
            assert len(frames)==len(ids)
            assert fid+1==m['n_frames']
            for i,fid in enumerate(ids):
                x=(i%3)*640;y=(i//3)*390
                canvas.paste(frames[fid].resize((640,360)),(x,y+30))
                draw.text((x+8,y+8),f'{m["video_id"]} f{fid} (original {m["width"]}x{m["height"]})',fill='white')
            canvas.save(out/f'{m["video_id"]}_sheet.png')
            records.append(dict(video_id=m['video_id'],frames=ids,video_sha256=sha(data),member=rel,sheet=f'{m["video_id"]}_sheet.png',
                                images={str(fid):sha((out/f'{m["video_id"]}_f{fid}.jpg').read_bytes()) for fid in ids}))
    dump(out/'input_identity.json',dict(archive=str(archive),archive_sha256=sha(archive.read_bytes()),manifest_sha256=sha(manifest_path.read_bytes()),videos=records))
    dump(out/'run_status.json',dict(status='ok',started_at=start,finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),exit_code=0,videos=len(records),frames=sum(len(r['frames']) for r in records),model_forwards=0,events_or_GT_read=False,server_access=False))
    (out/'exit_code.txt').write_text('0\n',encoding='utf8')
    print('Prepared image-only sheets:',len(records))

if __name__=='__main__':main()
