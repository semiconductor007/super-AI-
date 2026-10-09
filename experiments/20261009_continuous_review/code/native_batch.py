"""Batch native-frame magnification of manually proposed contact neighborhoods.

No model output or publisher event label is consumed. Proposals are not GT.
Each range retains every native frame; receipts bind crops and source identities.
"""
import argparse
import json
from PIL import Image, ImageDraw
from extract_review import ROOT, EXP, frames, sha


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--spec',required=True)
    a=ap.parse_args()
    spec_path=ROOT/a.spec
    spec=json.loads(spec_path.read_text(encoding='utf-8'))
    out=EXP/'runs'/'review_v1'/'native_batch'
    out.mkdir(parents=True,exist_ok=True)
    for test in sorted(set(p['test'] for p in spec['proposals'])):
        proposals=[p for p in spec['proposals'] if p['test']==test]
        native=ROOT/f'datasets/openttgames/test_{test}/test_{test}.mp4'
        wanted=sorted({fid for p in proposals for fid in range(p['start'],p['end']+1)})
        decoded=dict(frames(native,wanted,120))
        receipts=[]
        for p in proposals:
            crop=p['crop'];tw=480;th=round((crop[3]-crop[1])*tw/(crop[2]-crop[0]))
            ids=list(range(p['start'],p['end']+1));images=[]
            for offset in range(0,len(ids),24):
                group=ids[offset:offset+24]
                sheet=Image.new('RGB',(1920,30+((len(group)+3)//4)*(th+24)),'white')
                draw=ImageDraw.Draw(sheet)
                draw.text((5,5),f"{p['id']}; native120FPS; crop={crop}; proposal NOT GT",fill='black')
                for i,fid in enumerate(group):
                    x=(i%4)*tw;y=30+(i//4)*(th+24)
                    draw.text((x+5,y+3),f'{fid}  {fid/120:.4f}s',fill='black')
                    sheet.paste(decoded[fid].crop(crop).resize((tw,th)),(x,y+24))
                dest=out/f"{p['id']}_{offset//24:02}.jpg"
                if dest.exists():raise FileExistsError(dest)
                sheet.save(dest,quality=98)
                images.append(dict(path=str(dest.relative_to(ROOT)),sha256=sha(dest),frames=group))
            receipts.append(dict(proposal=p,images=images))
        receipt=out/f'test{test}_{spec_path.stem}_receipt.json'
        with receipt.open('xb') as f:
            f.write((json.dumps(dict(status='magnification_not_ground_truth',native_fps=120,
                media=str(native.relative_to(ROOT)),media_sha256=sha(native),
                spec=str(spec_path.relative_to(ROOT)),spec_sha256=sha(spec_path),
                helper_sha256=sha(__import__('pathlib').Path(__file__)),
                outputs_hidden=True,proposals=receipts),indent=2)+'\n').encode())
        print(json.dumps(dict(test=test,unique_frames=len(wanted),proposals=len(proposals),receipt=str(receipt))))


if __name__=='__main__':main()
