"""Static positive/negative examples from exact CLEAR match changes; no cherry-picked threshold."""
import argparse, collections, importlib.util, json, pathlib
import av, cv2, numpy as np
from PIL import Image,ImageDraw,ImageFont
import standard_metrics as m

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1)
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-dev'
    gt=m.group(m.rows(a.input/'gt.jsonl')); before=m.group(m.rows(a.reference)); after=m.group(m.rows(a.run/'M_GMC_predictions.jsonl'))
    spec=importlib.util.spec_from_file_location('old_masks',a.match_code); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    cases=[]; totals={'A_hit_M_missed':0,'A_missed_M_hit':0}
    for v in manifest['videos']:
        vid=v['video_id']; b,_=old.clear_matches(gt[vid],before[vid],v['n_frames']); c,_=old.clear_matches(gt[vid],after[vid],v['n_frames'])
        for label,diff in [('A_hit_M_missed',sorted(set(b)-set(c))),('A_missed_M_hit',sorted(set(c)-set(b)))]:
            totals[label]+=len(diff)
            if diff:
                f,tid=diff[0]; cases.append({'video_id':vid,'frame_id':f,'GT_id':tid,'label':label})
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19); shots=[]
    for vi,v in enumerate(manifest['videos']):
        vid=v['video_id']; wanted={e['frame_id'] for e in cases if e['video_id']==vid}
        if not wanted: continue
        with av.open(str((a.input/v['path']).resolve())) as video:
            for f,frame in enumerate(video.decode(video=0)):
                if f not in wanted: continue
                base=frame.to_ndarray(format='rgb24'); canvas=Image.new('RGB',(1920,420),'white'); d=ImageDraw.Draw(canvas)
                d.text((8,3),vid+f' 帧{f} / '+'；'.join(e['label']+f' GT{e["GT_id"]}' for e in cases if e['video_id']==vid and e['frame_id']==f),fill='black',font=font)
                for k,(name,stream) in enumerate([('GT',gt),('A',before),('M GMC',after)]):
                    im=cv2.resize(base,(640,360)).copy()
                    for r in stream[vid][f]:
                        tid=r['track_id']; x1,y1,x2,y2=[round(c/3) for c in r['bbox']]; color=(0,245,70) if k==0 else (int(65+tid*53%180),int(65+tid*97%180),int(65+tid*29%180))
                        cv2.rectangle(im,(x1,y1),(x2,y2),color,2); cv2.putText(im,str(tid),(x1,max(15,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA); cv2.putText(im,str(tid),(x1,max(15,y1-2)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                    d.text((k*640+5,28),name,fill='black',font=font); canvas.paste(Image.fromarray(im),(k*640,60))
                path=a.output/f'case_{vi+1:02d}_{f:03d}.jpg'; canvas.save(path,quality=92); shots.append({'video_id':vid,'frame_id':f,'path':str(path)})
                wanted.remove(f)
                if not wanted: break
    (a.output/'evidence.json').write_text(json.dumps({'totals':totals,'cases':cases,'shots':shots,'selection':'first exact CLEAR lost/gained per video, no tuning'},ensure_ascii=False,indent=2),encoding='utf-8')
    html='<!doctype html><meta charset="utf-8"><title>镜头补偿单项样例</title><style>body{max-width:1500px;margin:auto;font:16px/1.6 system-ui}img{width:100%}</style><h1>镜头补偿：未采用的单项试验</h1><p>左GT，中原A，右M镜头补偿。ID各栏独立；选择每视频首次真实补回及新漏GT人次。静态画面不能单独证明身份连续性。</p>'+''.join('<p>'+s['video_id']+' 第'+str(s['frame_id'])+'帧</p><img src="'+pathlib.Path(s['path']).name+'">' for s in shots)
    (a.output/'查看镜头补偿样例.html').write_text(html,encoding='utf-8')
    print(totals,'shots',len(shots))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','reference','run','match-code','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
