"""Four panels GT/A/G1/G3; fixed first cases show both restored hits and returned FP."""
import argparse, collections, hashlib, json, pathlib, subprocess
import av, cv2, imageio_ffmpeg, numpy as np

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def group(p):
    result=collections.defaultdict(lambda:collections.defaultdict(list))
    for line in p.read_text(encoding='utf-8').splitlines():
        r=json.loads(line); result[r['video_id']][r['frame_id']].append(r)
    return result

def main(a):
    cv2.setNumThreads(1); a.output.mkdir(parents=True,exist_ok=False)
    assert read(a.run/'process.json')['exit_code']==0
    manifest=read(a.input/'manifest.json'); assert manifest['name']=='basketball-internal-dev'
    streams=[group(a.input/'gt.jsonl'),group(a.run/'A_replay_predictions.jsonl'),group(a.run/'G1_replay_predictions.jsonl'),group(a.run/'G3_gate_predictions.jsonl')]
    decisions=group(a.run/'gate_decisions.jsonl'); report=read(a.run/'gate_report.json')
    # Fixed first examples per video/category, not hand-picked best outcomes.
    gt=streams[0]; examples=[]
    for v in manifest['videos']:
        vid=v['video_id']; buckets={}
        for f in range(v['n_frames']):
            d=decisions[vid][f][0]
            category=None
            if not d['G1_emit'] and d['emit']: category='restored_GT_nonempty' if gt[vid][f] else 'returned_empty_GT_outputs'
            elif not d['emit']: category='G3_false_close' if gt[vid][f] else 'still_closed_GT_empty'
            if category and d['pre_gate_tracks']>0 and category not in buckets:
                buckets[category]={'video_id':vid,'frame_id':f,'category':category,**d,'GT_boxes':len(gt[vid][f])}
        examples.extend(buckets.values())
    wanted=collections.defaultdict(set)
    for e in examples: wanted[e['video_id']].add(e['frame_id'])
    verified=[]; screenshots=[]
    for index,v in enumerate(manifest['videos'],1):
        vid=v['video_id']; dest=a.output/f'comparison_{index:02d}.mp4'
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1280x840','-r',str(v['fps']),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast',
            '-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
        with (a.output/f'encode_{index:02d}.log').open('xb') as log:
            enc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log); count=0
            try:
                with av.open(str((a.input/v['path']).resolve())) as src:
                    for f,frame in enumerate(src.decode(video=0)):
                        base=cv2.resize(frame.to_ndarray(format='bgr24'),(640,360)); d=decisions[vid][f][0]
                        canvas=np.zeros((840,1280,3),np.uint8)
                        cv2.putText(canvas,f'Clip {index} | frame {f}/749 | {f/v["fps"]:.2f}s | A/G IDs identical before filtering',
                            (12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1,cv2.LINE_AA)
                        labels=['GROUND TRUTH','A: NO GATE',f'G1 | p={d["prob_live"]:.3f} | '+('OPEN' if d['G1_emit'] else 'CLOSED'),f'G3 | p={d["prob_live"]:.3f} | '+('OPEN' if d['emit'] else 'CLOSED')]
                        for k,stream in enumerate(streams):
                            ox=(k%2)*640; oy=45+(k//2)*395; panel=base.copy()
                            rows=stream[vid][f]
                            for r in rows:
                                tid=r['track_id']; x1,y1,x2,y2=[int(round(x*s)) for x,s in zip(r['bbox'],[640/v['width'],360/v['height']]*2)]
                                color=(80,230,100) if k==0 else (int(65+tid*53%180),int(65+tid*97%180),int(65+tid*29%180))
                                cv2.rectangle(panel,(x1,y1),(x2,y2),color,2)
                                label=('T' if k==0 else 'ID')+str(tid)
                                cv2.putText(panel,label,(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
                                cv2.putText(panel,label,(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                            color=(120,170,255) if (k==3 and not d['emit']) or (k==2 and not d['G1_emit']) else (235,235,235)
                            cv2.putText(canvas,labels[k]+f' | {len(rows)} boxes',(ox+8,oy+22),cv2.FONT_HERSHEY_SIMPLEX,.51,color,1,cv2.LINE_AA)
                            canvas[oy+30:oy+390,ox:ox+640]=panel
                        enc.stdin.write(canvas.tobytes()); count+=1
                        if f in wanted[vid]:
                            shot=a.output/f'case_{index:02d}_{f:03d}.jpg'; assert cv2.imwrite(str(shot),canvas)
                            screenshots.append({'video_id':vid,'frame_id':f,'path':str(shot),'cases':[e for e in examples if e['video_id']==vid and e['frame_id']==f]})
                enc.stdin.close(); assert enc.wait()==0
            finally:
                if enc.poll() is None: enc.kill()
        with av.open(str(dest)) as video:
            s=video.streams.video[0]; n=sum(1 for _ in video.decode(video=0)); assert n==count==v['n_frames']
            verified.append({'video_id':vid,'path':str(dest),'frames':n,'fps':float(s.average_rate),'codec':s.codec_context.name,'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
        print('rendered and decoded',index,'/9',vid,flush=True)
    save(a.output/'verification.json',verified); save(a.output/'screenshots.json',screenshots)
    save(a.output/'review_examples.json',examples)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','run','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
