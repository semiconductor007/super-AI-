"""Fixed source/annotation overview before model inference; not a GT relabeling tool."""
import argparse,json,zipfile
from fractions import Fraction
from pathlib import Path
from PIL import Image,ImageDraw
from acquire import dump,sha
EXP=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--complete',action='store_true');a=ap.parse_args()
    inv=json.loads((EXP/'source_inventory.json').read_text());rows=[];tiles=[]
    import av
    for row in inv['videos']:
        i=row['test_id'];p=a.root/'datasets/openttgames'/('test_'+str(i))/('test_'+str(i)+'.mp4')
        if not p.exists():continue
        selected=[row['bounce_frames'][0],row['bounce_frames'][len(row['bounce_frames'])//2],row['bounce_frames'][-1]]
        with av.open(str(p)) as c:
            s=c.streams.video[0];s.thread_count=4;got={}
            for wanted in selected:
                c.seek(int(Fraction(wanted,120)/s.time_base),stream=s,backward=True,any_frame=False)
                for f in c.decode(s):
                    native_id=Fraction(f.pts)*f.time_base*120
                    assert native_id.denominator==1
                    fid=int(native_id)
                    if fid<wanted:continue
                    assert fid==wanted,'Seek skipped requested source frame'
                    image=f.to_image();image.thumbnail((480,270));tile=Image.new('RGB',(480,295),'white');tile.paste(image,(0,25))
                    ImageDraw.Draw(tile).text((5,5),'test_'+str(i)+' native '+str(fid)+' / '+str(round(fid/120,2))+'s',fill='black');got[fid]=tile
                    break
        assert len(got)==len(set(selected));tiles.extend(got[f] for f in selected)
        rows.append(dict(test_id=i,native_frames_selected=selected,selection='First/middle/last supplied bounce, before any model output',source_video_sha256=sha(p)))
    if a.complete:assert len(rows)==6
    canvas=Image.new('RGB',(1440,len(rows)*295),'white')
    for j,tile in enumerate(tiles):canvas.paste(tile,((j%3)*480,(j//3)*295))
    suffix='complete' if a.complete else 'available'
    dest=EXP/'analysis'/('source_overview_'+suffix+'.jpg');canvas.save(dest,quality=92)
    dump(EXP/'analysis'/('source_overview_'+suffix+'.json'),dict(videos=rows,image_path=str(dest),image_sha256=sha(dest),model_predictions_seen=False,
            scope='Visual source clues only; event labels not relabeled, independent match identities not proved'))
    print(dest)
if __name__=='__main__':main()
