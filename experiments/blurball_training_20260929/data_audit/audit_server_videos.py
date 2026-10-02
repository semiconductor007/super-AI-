"""CPU-only audit of decoded dimensions/counts; metadata and frame overlays, no GT."""
import json
from collections import Counter
import hashlib
from pathlib import Path
import time

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/mnt/storage/datasets/pp_train_data')
PUBLIC = Path('/participant/pingpang/public_data')
OUT = Path('/mnt/storage/experiments/blurball_training_20260929/data_audit')
OUT.mkdir(parents=True, exist_ok=True)
cv2.setNumThreads(1)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def font(size=16):
    p=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(p),size) if p.exists() else ImageFont.load_default()


def fingerprints(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients=cv2.dct(small)[:8,:8].reshape(-1)[1:]
    threshold=np.median(coefficients)
    phash=sum(int(x>threshold)<<i for i,x in enumerate(coefficients))
    return format(phash,'016x')


docs=[json.loads(p.read_text()) for p in sorted((ROOT/'annotations').glob('*/*.json'))]
rows=[]
for doc in docs:
    path=ROOT/doc['video_path']
    with av.open(str(path)) as container:
        stream=container.streams.video[0];stream.thread_count=1
        first=next(container.decode(stream))
        rows.append({'video_id':doc['video_id'],'group_id':doc['video_id'].split('_')[0],
                     'video_path':str(path),'annotation_width':doc['frame_width'],'annotation_height':doc['frame_height'],
                     'actual_width':first.width,'actual_height':first.height,'average_rate':str(stream.average_rate),
                     'container_frame_count':stream.frames,'annotation_frame_count':doc['num_frames'],
                     'dimensions_match':(first.width,first.height)==(doc['frame_width'],doc['frame_height']),
                     'container_count_matches':stream.frames==doc['num_frames'],
                     'annotation_to_video_scale_x':first.width/doc['frame_width'],
                     'annotation_to_video_scale_y':first.height/doc['frame_height']})
preliminary={'n_videos':len(rows),'all_dimensions_match':all(r['dimensions_match'] for r in rows),
             'all_container_frame_counts_match':all(r['container_count_matches'] for r in rows),
             'actual_resolution_counts':dict(Counter(f"{r['actual_width']}x{r['actual_height']}" for r in rows)),
             'fps_counts':dict(Counter(r['average_rate'] for r in rows)), 'videos':rows}
(OUT/'video_metadata_preliminary.json').write_text(json.dumps(preliminary,ensure_ascii=False,indent=2))
print('PRELIMINARY',json.dumps({k:v for k,v in preliminary.items() if k!='videos'},ensure_ascii=False),flush=True)

# Overlay sampling is deterministic: each resolution's first labeled frame and
# the largest annotated ball. A group sheet uses each group's first labeled frame.
samples, group_samples={},{}
for doc in docs:
    labeled=[f for f in doc['frames'] if any(a['label']=='ball' and a['bbox_xyxy'] for a in f['annotations'])]
    if not labeled:continue
    first=labeled[0]['frame_id'];group=doc['video_id'].split('_')[0]
    key=f"{doc['frame_width']}x{doc['frame_height']}"
    samples.setdefault(key,(doc['video_id'],first))
    group_samples.setdefault(group,(doc['video_id'],first))
largest=max(( (b[2]-b[0])*(b[3]-b[1]),d['video_id'],f['frame_id'])
            for d in docs for f in d['frames'] for a in f['annotations'] if a['label']=='ball' for b in a['bbox_xyxy'])
samples['largest_ball_area']=(largest[1],largest[2])
outlier=next((d['video_id'],f['frame_id']) for d in docs for f in d['frames'] for a in f['annotations']
             if a['label']=='ball' for b in a['bbox_xyxy']
             if b[0]<0 or b[1]<0 or b[2]>d['frame_width'] or b[3]>d['frame_height'])
samples['first_boundary_crossing_ball']=outlier
sample_wanted=set(samples.values())|set(group_samples.values())
decoded_samples={};signature_rows=[];start=time.monotonic()
for doc,row in zip(docs,rows):
    n=0;shapes=Counter();pts=[]
    sig_frames={0,doc['num_frames']//2,doc['num_frames']-1}
    with av.open(row['video_path']) as container:
        stream=container.streams.video[0];stream.thread_count=1
        for fid,frame in enumerate(container.decode(stream)):
            n+=1;shapes[f'{frame.width}x{frame.height}']+=1
            pts.append(float(frame.pts*frame.time_base) if frame.pts is not None else None)
            if fid in sig_frames or (doc['video_id'],fid) in sample_wanted:
                rgb=frame.to_ndarray(format='rgb24')
                if fid in sig_frames:signature_rows.append({'video_id':doc['video_id'],'group_id':row['group_id'],
                    'frame_id':fid,'phash63':fingerprints(rgb)})
                if (doc['video_id'],fid) in sample_wanted:decoded_samples[(doc['video_id'],fid)]=rgb
    row['decoded_frames']=n;row['decoded_count_matches']=n==doc['num_frames']
    row['decoded_shape_histogram']=dict(shapes)
    row['all_decoded_dimensions_match']=set(shapes)=={f"{doc['frame_width']}x{doc['frame_height']}"}
    row['sha256']=sha(Path(row['video_path']))
    row['pts_present_all_frames']=all(t is not None for t in pts)
    row['pts_strictly_increasing']=all(a is not None and b is not None and b>a for a,b in zip(pts,pts[1:]))
    print('DECODED',doc['video_id'],n,flush=True)

public=json.loads((PUBLIC/'manifest.json').read_text())['videos']
public_hashes=[];public_sigs=[]
for meta in public:
    path=PUBLIC/meta['path'];public_hashes.append({'video_id':meta['video_id'],'path':str(path),'sha256':sha(path)})
    with av.open(str(path)) as container:
        stream=container.streams.video[0];stream.thread_count=1
        wanted={0,meta['n_frames']//2,meta['n_frames']-1}
        for fid,frame in enumerate(container.decode(stream)):
            if fid in wanted:
                public_sigs.append({'video_id':meta['video_id'],'frame_id':fid,'phash63':fingerprints(frame.to_ndarray(format='rgb24'))})
            if fid>=max(wanted):break
matches=[{'train_video_id':r['video_id'],'public_video_id':p['video_id'],'sha256':r['sha256']}
         for r in rows for p in public_hashes if r['sha256']==p['sha256']]
nearest=[]
for pub in public_sigs:
    train=min(signature_rows,key=lambda t:(int(t['phash63'],16)^int(pub['phash63'],16)).bit_count())
    nearest.append({'public':pub,'nearest_sampled_training_frame':train,
                    'hamming_distance':(int(train['phash63'],16)^int(pub['phash63'],16)).bit_count()})

docs_by_id={d['video_id']:d for d in docs}
def overlay(vid,fid,width=640):
    raw=decoded_samples[(vid,fid)];h,w=raw.shape[:2];height=round(h*width/w)
    image=Image.fromarray(cv2.resize(raw,(width,height),interpolation=cv2.INTER_AREA));draw=ImageDraw.Draw(image)
    doc=docs_by_id[vid];sx=width/doc['frame_width'];sy=height/doc['frame_height']
    colors={'ball':'#ffff00','table':'#00ffff','player':'#30ff60','referee':'#ff60ff'}
    frame=next(f for f in doc['frames'] if f['frame_id']==fid)
    for a in frame['annotations']:
        for b in a['bbox_xyxy']:
            coords=(b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy)
            draw.rectangle(coords,outline=colors.get(a['label'],'white'),width=2)
            if a['label']=='ball':
                x=(coords[0]+coords[2])/2;y=(coords[1]+coords[3])/2
                draw.line((x-8,y,x+8,y),fill='#ffff00',width=2);draw.line((x,y-8,x,y+8),fill='#ffff00',width=2)
    return image
can=Image.new('RGB',(1280,3*420+80),'#111827');draw=ImageDraw.Draw(can)
draw.text((12,10),'Annotation overlay | ball yellow / table cyan / player green / referee magenta',font=font(20),fill='white')
for i,(name,(vid,fid)) in enumerate(samples.items()):
    tile=overlay(vid,fid);x=(i%2)*640;y=60+(i//2)*420
    draw.text((x+10,y),f'{name} | {vid} frame {fid}',font=font(),fill='white');can.paste(tile,(x,y+30))
can.save(OUT/'annotation_alignment_examples.png')
sheet=Image.new('RGB',(5*384,5*250+70),'#111827');draw=ImageDraw.Draw(sheet)
draw.text((12,10),'First labeled frame per group | grouping IDs are NOT verified match IDs',font=font(20),fill='white')
for i,(group,(vid,fid)) in enumerate(sorted(group_samples.items())):
    x=(i%5)*384;y=50+(i//5)*250
    draw.text((x+8,y),f'group {group} | {vid} f{fid}',font=font(),fill='white');sheet.paste(overlay(vid,fid,384),(x,y+25))
sheet.save(OUT/'group_contact_sheet.png')
report={**preliminary,'videos':rows,'decoded_frames':sum(r['decoded_frames'] for r in rows),
        'all_decoded_frame_counts_match':all(r['decoded_count_matches'] for r in rows),
        'all_decoded_dimensions_match':all(r['all_decoded_dimensions_match'] for r in rows),
        'elapsed_decode_and_analysis_seconds':time.monotonic()-start,
        'public_video_hashes':public_hashes,'byte_identical_train_public_pairs':matches,
        'sampled_scene_fingerprints':signature_rows,'public_sampled_nearest_train_frames':nearest,
        'overlap_limitation':'Zero byte-identical pairs only rules out exact MP4-file duplicates. Different encodes, crops, adjacent rallies and the same match remain possible. Three sampled perceptual hashes per clip are a nonexhaustive visual triage, not proof of no source overlap.',
        'sample_selection':samples,'group_sample_selection':group_samples}
(OUT/'video_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('FINAL',json.dumps({k:report[k] for k in ('n_videos','all_dimensions_match','all_decoded_dimensions_match','decoded_frames','all_decoded_frame_counts_match','byte_identical_train_public_pairs','elapsed_decode_and_analysis_seconds')},ensure_ascii=False),flush=True)
