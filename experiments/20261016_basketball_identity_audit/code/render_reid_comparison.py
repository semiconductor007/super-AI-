"""Three-panel full-length GT/A/trained-ReID video evidence; no model inference."""
import argparse,collections,hashlib,json,pathlib,subprocess
import av,cv2,imageio_ffmpeg,numpy as np

def grouped(path):
    out=collections.defaultdict(lambda:collections.defaultdict(list))
    for line in path.read_text(encoding='utf-8').splitlines():
        r=json.loads(line); out[r['video_id']][r['frame_id']].append(r)
    return out

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1)
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev' and len(manifest['videos'])==9
    streams=[grouped(a.input/'gt.jsonl'),grouped(a.reference),grouped(a.candidate)]
    labels=['GROUND TRUTH',a.reference_label,a.candidate_label]; prefixes=['G','A','R']; verified=[]
    for index,v in enumerate(manifest['videos'],1):
        dest=a.output/f'comparison_{index:02d}.mp4'
        command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1920x440','-r',str(v['fps']),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast',
            '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
        with (a.output/f'encode_{index:02d}.log').open('xb') as log:
            encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log); count=0
            try:
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for f,frame in enumerate(video.decode(video=0)):
                        base=cv2.resize(frame.to_ndarray(format='bgr24'),(640,360)); canvas=np.zeros((440,1920,3),np.uint8)
                        cv2.putText(canvas,f'Video {index} | frame {f}/{v["n_frames"]-1} | G/A/R IDs independent',
                            (12,61),cv2.FONT_HERSHEY_SIMPLEX,.6,(220,225,230),1,cv2.LINE_AA)
                        for k,(rows,label,prefix) in enumerate(zip(streams,labels,prefixes)):
                            panel=base.copy()
                            for r in rows[v['video_id']][f]:
                                x1,y1,x2,y2=[int(round(x/3)) for x in r['bbox']]; tid=r['track_id']
                                color=(80,230,100) if k==0 else (int(65+tid*53%180),int(65+tid*97%180),int(65+tid*29%180))
                                cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                                cv2.putText(panel,prefix+str(tid),(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
                                cv2.putText(panel,prefix+str(tid),(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                            canvas[80:,k*640:(k+1)*640]=panel
                            cv2.putText(canvas,label,(k*640+12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(235,235,235),1,cv2.LINE_AA)
                        encoder.stdin.write(canvas.tobytes()); count+=1
                        if f==300: assert cv2.imwrite(str(a.output/f'frame300_{index:02d}.jpg'),canvas)
                encoder.stdin.close(); assert encoder.wait()==0
            finally:
                if encoder.poll() is None: encoder.kill()
        with av.open(str(dest)) as video: n=sum(1 for _ in video.decode(video=0))
        assert n==count==v['n_frames']
        verified.append({'video_id':v['video_id'],'path':str(dest.resolve()),'frames':n,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
        print('rendered/decoded',index,'/9',v['video_id'],n,'frames',flush=True)
    (a.output/'verification.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.output/'查看外观对照.md').write_text('# GT / '+a.reference_label+' / '+a.candidate_label+'\n\n仅绘制已保存的完整预测，不是推理速度测试；不同方案的ID编号独立。\n\n'+
        '\n'.join(f'- [{r["video_id"]}]({r["path"]})' for r in verified)+'\n',encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['input','reference','candidate','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    p.add_argument('--reference-label',default='A MOTION / LOW RECOVERY')
    p.add_argument('--candidate-label',default='R2 TRAINED APPEARANCE')
    main(p.parse_args())
