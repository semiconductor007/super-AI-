"""CPU content-overlap triage: ALL train frames vs public first/middle/last.

No event GT is opened. Low-resolution nearest-neighbors are evidence for manual
review, not proof of duplicate clips. Continuity compares neighboring motion.
"""
from collections import defaultdict
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path('/mnt/storage/datasets/pp_train_data')
PUBLIC=Path('/participant/pingpang/public_data')
OUT=Path('/mnt/storage/experiments/blurball_training_20260929/data_audit')
cv2.setNumThreads(1)


def small(frame):
    return frame.reformat(width=64,height=36,format='gray').to_ndarray()


def correlation(a,b):
    a=a.astype(float).ravel();b=b.astype(float).ravel();a-=a.mean();b-=b.mean()
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denominator) if denominator>1e-8 else None


def load_rgb(path,wanted):
    result={}
    with av.open(str(path)) as container:
        stream=container.streams.video[0];stream.thread_count=1
        for fid,frame in enumerate(container.decode(stream)):
            if fid in wanted:result[fid]=frame.to_ndarray(format='rgb24')
            if fid>=max(wanted):break
    return result


start=time.monotonic();training=[];index=[];clips={};clip_paths={};fps={}
for jp in sorted((ROOT/'annotations').glob('*/*.json')):
    doc=json.loads(jp.read_text());vid=doc['video_id'];clip_paths[vid]=str(ROOT/doc['video_path']);frames=[]
    with av.open(clip_paths[vid]) as container:
        stream=container.streams.video[0];stream.thread_count=1;fps[vid]=float(stream.average_rate)
        for fid,frame in enumerate(container.decode(stream)):
            image=small(frame);training.append(image);frames.append(image);index.append((vid,fid))
    clips[vid]=np.asarray(frames)
    print('INDEXED',vid,len(frames),flush=True)
training=np.asarray(training,dtype=np.float32)
flat=training.reshape(len(training),-1)
norm2=np.mean(flat**2,axis=1)
mean=flat.mean(axis=1);std=flat.std(axis=1)
allrows=[];public_docs=json.loads((PUBLIC/'manifest.json').read_text())['videos'];public_cache={};public_paths={}
for meta in public_docs:
    vid=meta['video_id'];path=PUBLIC/meta['path'];public_paths[vid]=str(path)
    anchors=sorted({0,meta['n_frames']//2,meta['n_frames']-1});frames=[]
    with av.open(str(path)) as container:
        stream=container.streams.video[0];stream.thread_count=1;public_fps=float(stream.average_rate)
        for fid,frame in enumerate(container.decode(stream)):frames.append(small(frame))
    frames=np.asarray(frames);public_cache[vid]=frames
    for anchor in anchors:
        query=frames[anchor].astype(np.float32).ravel()
        mse=np.maximum(0,norm2+np.mean(query**2)-2*(flat@query)/len(query))
        cov=(flat@query)/len(query)-mean*query.mean()
        ncc=cov/np.maximum(std*query.std(),1e-5)
        best_indices=np.argsort(mse)
        candidates=[];seen=set()
        for ix in best_indices:
            tid,tf=index[int(ix)]
            if tid in seen:continue
            seen.add(tid)
            candidates.append({'train_video_id':tid,'train_frame_id':tf,
                               'rmse_gray_0_to_255':float(np.sqrt(mse[ix])),
                               'normalized_cross_correlation':float(ncc[ix])})
            if len(candidates)==5:break
        best=candidates[0];tid=best['train_video_id'];tf=best['train_frame_id']
        tests=[]
        for ratio in sorted({1.0,fps[tid]/public_fps}):
            for shift in (-2,-1,0,1,2):
                pairs=[(anchor+d,round(tf+shift+d*ratio)) for d in range(-3,4)
                       if 0<=anchor+d<len(frames) and 0<=round(tf+shift+d*ratio)<len(clips[tid])]
                if len(pairs)<3:continue
                pub=np.asarray([frames[p] for p,t in pairs],dtype=np.float32)
                tr=np.asarray([clips[tid][t] for p,t in pairs],dtype=np.float32)
                tests.append({'train_per_public_frame_ratio':ratio,'train_anchor_shift':shift,'pairs':pairs,
                              'mean_frame_rmse':float(np.mean(np.sqrt(np.mean((pub-tr)**2,axis=(1,2))))),
                              'motion_difference_correlation':correlation(np.diff(pub,axis=0),np.diff(tr,axis=0)),
                              'public_motion_rms':float(np.sqrt(np.mean(np.diff(pub,axis=0)**2))),
                              'training_motion_rms':float(np.sqrt(np.mean(np.diff(tr,axis=0)**2)))})
        continuity=min(tests,key=lambda t:t['mean_frame_rmse']) if tests else None
        allrows.append({'public_video_id':vid,'public_frame_id':anchor,'top5_distinct_training_clips_by_rmse':candidates,
                        'highest_ncc_any_training_frame':float(ncc.max()),
                        'highest_ncc_frame':dict(zip(('train_video_id','train_frame_id'),index[int(ncc.argmax())])),
                        'continuity_for_best_rmse_candidate':continuity})
        print('PUBLIC',vid,anchor,json.dumps(best),flush=True)

# Render public samples and their actual nearest frames side by side. This
# makes different venues/players visible and prevents background-only claims.
wanted_train=defaultdict(set);wanted_public=defaultdict(set)
for row in allrows:
    best=row['top5_distinct_training_clips_by_rmse'][0]
    wanted_train[best['train_video_id']].add(best['train_frame_id'])
    wanted_public[row['public_video_id']].add(row['public_frame_id'])
rgb_train={vid:load_rgb(clip_paths[vid],ids) for vid,ids in wanted_train.items()}
rgb_public={vid:load_rgb(public_paths[vid],ids) for vid,ids in wanted_public.items()}
fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(fp,14) if Path(fp).exists() else ImageFont.load_default()
figures=[]
for page in range(3):
    canvas=Image.new('RGB',(6*320,5*220+50),'#111827');draw=ImageDraw.Draw(canvas)
    draw.text((10,10),'Public first/middle/last (left each pair) vs nearest training frame (right). Nearest does not imply overlap.',font=font,fill='white')
    for rowno,meta in enumerate(public_docs[page*5:(page+1)*5]):
        rows=[r for r in allrows if r['public_video_id']==meta['video_id']]
        for col,row in enumerate(rows):
            best=row['top5_distinct_training_clips_by_rmse'][0]
            tid,tf=best['train_video_id'],best['train_frame_id'];pf=row['public_frame_id']
            x=col*640;y=50+rowno*220
            draw.text((x+5,y),f'{meta["video_id"]} f{pf}',font=font,fill='white')
            draw.text((x+325,y),f'{tid} f{tf} RMSE={best["rmse_gray_0_to_255"]:.1f}',font=font,fill='white')
            for offset,rgb in ((0,rgb_public[meta['video_id']][pf]),(320,rgb_train[tid][tf])):
                canvas.paste(Image.fromarray(cv2.resize(rgb,(320,180),interpolation=cv2.INTER_AREA)),(x+offset,y+25))
    dest=OUT/f'public_train_nearest_page_{page+1}.png';canvas.save(dest);figures.append(str(dest))
report={'method':'Every decoded training frame resized to 64x36 grayscale. Public first/middle/last queried against all frames by full-frame RMSE and normalized correlation; best RMSE candidates checked against ±3-frame motion, allowing frame-rate ratio and ±2 local alignment.',
        'ground_truth_used':False,'gpu_used':False,'training_frames_indexed':len(training),'public_queries':len(allrows),
        'top_candidates':allrows,'nearest_candidate_figures':figures,
        'minimum_nearest_frame_rmse':min(r['top5_distinct_training_clips_by_rmse'][0]['rmse_gray_0_to_255'] for r in allrows),
        'maximum_best_candidate_ncc':max(r['top5_distinct_training_clips_by_rmse'][0]['normalized_cross_correlation'] for r in allrows),
        'elapsed_seconds':time.monotonic()-start,
        'interpretation':'These statistics do not automatically certify overlap or separation. Re-encodes of identical full frames should have low residuals and coherent motion, while similar static backgrounds can have high correlation without content identity. Cropping, overlays, speed changes and unsampled public intervals can escape this check. Manual review must state what was or was not confirmed.'}
(OUT/'content_overlap_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
print('OVERLAP_FINAL',json.dumps({k:report[k] for k in ('training_frames_indexed','public_queries','minimum_nearest_frame_rmse','maximum_best_candidate_ncc','elapsed_seconds')}),flush=True)
