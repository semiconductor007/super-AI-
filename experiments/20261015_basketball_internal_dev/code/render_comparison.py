"""Full-length GT / B0 / ByteTrack viewing, with native H264 playback."""
import argparse, collections, hashlib, json, pathlib, subprocess
import av, cv2, imageio_ffmpeg, numpy as np
from PIL import Image

def grouped(path):
    result=collections.defaultdict(lambda:collections.defaultdict(list))
    for line in path.read_text(encoding='utf-8').splitlines():
        row=json.loads(line); result[row['video_id']][row['frame_id']].append(row)
    return result

def main():
    ap=argparse.ArgumentParser()
    for name in ['input','baseline-pred','candidate-pred','output']:
        ap.add_argument('--'+name,type=pathlib.Path,required=True)
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev'
    gt=grouped(args.input/'gt.jsonl'); base=grouped(args.baseline_pred); cand=grouped(args.candidate_pred)
    sheets=[]; verified=[]
    for index,v in enumerate(manifest['videos'],1):
        vid=v['video_id']; path=args.output/f'comparison_{index:02d}.mp4'
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1920x440','-r',str(v['fps']),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','22',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        with (args.output/f'encode_{index}.log').open('wb') as log:
            p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
            count=0
            try:
                with av.open(str(args.input/v['path'])) as src:
                    for f,frame in enumerate(src.decode(video=0)):
                        image=cv2.resize(frame.to_ndarray(format='bgr24'),(640,360))
                        canvas=np.zeros((440,1920,3),np.uint8)
                        for k,(stream,label,prefix) in enumerate([(gt,'GROUND TRUTH','G'),(base,'B0 ORIGINAL','B'),(cand,'C1 BYTETRACK','C')]):
                            panel=image.copy(); boxes=stream[vid][f]
                            for row in boxes:
                                x1,y1,x2,y2=[int(round(a/3)) for a in row['bbox']]; tid=row['track_id']
                                color=(70,225,100) if prefix=='G' else (int(70+tid*53%170),int(70+tid*97%170),int(70+tid*29%170))
                                cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                                cv2.putText(panel,f'{prefix}{tid}',(max(0,x1),max(15,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
                                cv2.putText(panel,f'{prefix}{tid}',(max(0,x1),max(15,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                            canvas[80:,k*640:(k+1)*640]=panel
                            cv2.putText(canvas,f'{label} | {len(boxes)} boxes',(k*640+12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(225,235,225),2,cv2.LINE_AA)
                        text=f'Video {index} | frame {f:03d}/{v["n_frames"]-1} | {f/v["fps"]:.2f}s | G / B / C ID numbers are independent'
                        cv2.putText(canvas,text,(12,59),cv2.FONT_HERSHEY_SIMPLEX,.6,(215,220,215),1,cv2.LINE_AA)
                        if not gt[vid][f]:
                            cv2.putText(canvas,'NO GT BOXES IN THIS FRAME',(1100,59),cv2.FONT_HERSHEY_SIMPLEX,.6,(70,100,255),2,cv2.LINE_AA)
                        p.stdin.write(canvas.tobytes()); count+=1
                        if f==300:
                            sheets.append(Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)))
                        if f%250==0: print('render',index,f,flush=True)
                p.stdin.close(); rc=p.wait()
                if rc: raise RuntimeError('Encoder failed '+str(rc))
            finally:
                if p.poll() is None: p.kill()
        with av.open(str(path)) as src:
            stream=src.streams.video[0]; n=sum(1 for _ in src.decode(video=0))
            assert n==count==v['n_frames']
            verified.append({'video_id':vid,'path':str(path),'frames':n,'codec':stream.codec_context.name,
                'fps':float(stream.average_rate),'bytes':path.stat().st_size,
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    sheet=Image.new('RGB',(1920,440*len(sheets)))
    for i,img in enumerate(sheets): sheet.paste(img,(0,i*440))
    sheet.save(args.output/'contact_sheet.jpg',quality=87)
    (args.output/'verification.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
    print('All',len(verified),'comparison videos decoded successfully.',flush=True)

if __name__=='__main__': main()
