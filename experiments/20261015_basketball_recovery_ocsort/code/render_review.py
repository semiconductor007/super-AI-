"""Full-length four-panel evidence for the two isolated tracker interventions."""
import argparse, collections, hashlib, json, pathlib, subprocess
import av, cv2, imageio_ffmpeg, numpy as np

def group(p):
    result=collections.defaultdict(lambda:collections.defaultdict(list))
    for line in p.read_text(encoding='utf-8').splitlines():
        r=json.loads(line); result[r['video_id']][r['frame_id']].append(r)
    return result

def main():
    ap=argparse.ArgumentParser()
    for name in ['input','run','output']:
        ap.add_argument('--'+name,type=pathlib.Path,required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev'
    streams=[group(a.input/'gt.jsonl'),*[group(a.run/n/'predictions.jsonl') for n in ['D_C1','A_recovery','B_OCSORT']]]
    labels=['GROUND TRUTH','C1 BYTETRACK','A GUARDED LOW RECOVERY','B OC-SORT']
    prefixes=['G','C','A','O']
    diagnosis=json.loads((a.run/'low_pool_diagnosis.json').read_text(encoding='utf-8'))
    transitions=json.loads((a.run/'transitions.json').read_text(encoding='utf-8'))
    examples=[{'sample_type':'pool_'+e['bucket'],**e} for e in diagnosis['examples']]
    for variant,t in transitions.items():
        examples.extend({'sample_type':variant+'_introduced_FN',**e} for e in t['lost_examples'])
        examples.extend({'sample_type':variant+'_recovered_FN',**e} for e in t['recovered_examples'])
    (a.output/'review_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    wanted=collections.defaultdict(set)
    for e in examples: wanted[e['video_id']].add(e['frame_id'])
    verified=[]; screenshots=[]
    for index,v in enumerate(manifest['videos'],1):
        vid=v['video_id']; dest=a.output/f'comparison_{index:02d}.mp4'
        command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1280x820','-r',str(v['fps']),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast',
            '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
        with (a.output/f'encode_{index:02d}.log').open('xb') as log:
            enc=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
            count=0
            try:
                with av.open(str((a.input/v['path']).resolve())) as src:
                    for f,frame in enumerate(src.decode(video=0)):
                        base=cv2.resize(frame.to_ndarray(format='bgr24'),(640,360))
                        canvas=np.zeros((820,1280,3),np.uint8)
                        cv2.putText(canvas,f'Video {index} | frame {f}/{v["n_frames"]-1} | {f/v["fps"]:.2f}s | G / C / A / O IDs independent',
                            (12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1,cv2.LINE_AA)
                        for k,(rows,label,prefix) in enumerate(zip(streams,labels,prefixes)):
                            ox=(k%2)*640; oy=40+(k//2)*390
                            panel=base.copy()
                            for r in rows[vid][f]:
                                x1,y1,x2,y2=[int(round(x/3)) for x in r['bbox']]; tid=r['track_id']
                                color=(80,230,100) if k==0 else (int(65+tid*53%180),int(65+tid*97%180),int(65+tid*29%180))
                                cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                                cv2.putText(panel,prefix+str(tid),(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
                                cv2.putText(panel,prefix+str(tid),(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                            cv2.putText(canvas,f'{label} | {len(rows[vid][f])} boxes',(ox+10,oy+22),cv2.FONT_HERSHEY_SIMPLEX,.58,(235,235,235),1,cv2.LINE_AA)
                            canvas[oy+30:oy+390,ox:ox+640]=panel
                        enc.stdin.write(canvas.tobytes()); count+=1
                        if f in wanted[vid]:
                            shot=a.output/f'case_{index:02d}_{f:03d}.jpg'
                            assert cv2.imwrite(str(shot),canvas)
                            screenshots.append({'video_id':vid,'frame_id':f,'path':str(shot),
                                'cases':[e for e in examples if e['video_id']==vid and e['frame_id']==f]})
                        if f%250==0: print('render',index,f,flush=True)
                enc.stdin.close(); assert enc.wait()==0
            finally:
                if enc.poll() is None: enc.kill()
        with av.open(str(dest)) as encoded:
            stream=encoded.streams.video[0]; n=sum(1 for _ in encoded.decode(video=0))
            assert n==count==v['n_frames']
            verified.append({'video_id':vid,'path':str(dest),'frames':n,'codec':stream.codec_context.name,
                'fps':float(stream.average_rate),'bytes':dest.stat().st_size,
                'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    for name,data in [('verification.json',verified),('screenshots.json',screenshots)]:
        (a.output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('All 9 four-panel videos fully decoded; review screenshots saved.',flush=True)

if __name__=='__main__': main()
