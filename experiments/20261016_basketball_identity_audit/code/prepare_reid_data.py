"""Reuse exported train-only images; video-local identities and same-video negatives."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        verify=json.loads((a.images/'verification.json').read_text(encoding='utf-8')); assert not verify['original_dev_and_holdout_used']
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-train'
        gt=collections.defaultdict(list)
        for s in (a.input/'gt.jsonl').read_text(encoding='utf-8').splitlines():
            r=json.loads(s); gt[r['video_id'],r['frame_id']].append(r)
        frames=[json.loads(s) for s in (a.images/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        records=[]; skipped_small=0; counts=collections.Counter()
        for index,r in enumerate(frames):
            with Image.open(r['image']) as image:
                assert sha(pathlib.Path(r['image']))==r['image_sha256']
                for row in gt[r['video_id'],r['frame_id']]:
                    x1,y1,x2,y2=row['bbox']
                    if x2-x1<16 or y2-y1<32: skipped_small+=1; continue
                    box=[int(np.floor(x1)),int(np.floor(y1)),int(np.ceil(x2)),int(np.ceil(y2))]
                    crop=image.crop(box).resize((128,256),Image.Resampling.BILINEAR)
                    name=pathlib.Path(r['image']).stem+f'_id{row["track_id"]:03d}.jpg'; dest=a.output/'crops'/r['subset']/name
                    dest.parent.mkdir(parents=True,exist_ok=True); crop.save(dest,quality=92)
                    records.append({'video_id':r['video_id'],'game':r['game'],'frame_id':r['frame_id'],'track_id':row['track_id'],
                        'identity_key':[r['video_id'],row['track_id']],'subset':r['subset'],'bbox':row['bbox'],'crop':str(dest),'sha256':sha(dest)})
                    counts[r['subset']]+=1
            if (index+1)%200==0: print('ReID crops',index+1,'/',len(frames),flush=True)
        with (a.output/'crops.jsonl').open('x',encoding='utf-8') as f:
            for r in records: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        pairs=collections.defaultdict(list)
        for i,r in enumerate(records): pairs[r['video_id'],r['track_id']].append(i)
        identities=[{'video_id':v,'track_id':t,'indices':idx,'subset':records[idx[0]]['subset']} for (v,t),idx in sorted(pairs.items()) if len(idx)>=2]
        save(a.output/'identities.json',identities)
        # A fixed query/gallery protocol, no temporally adjacent positive crops.
        evals=[]
        for identity in identities:
            if identity['subset']!='val': continue
            seq=[records[i] for i in identity['indices']]; query=seq[len(seq)//2]
            gallery=[q for q in records if q['video_id']==query['video_id'] and abs(q['frame_id']-query['frame_id'])>=90]
            if any(q['track_id']==query['track_id'] for q in gallery):
                evals.append({'video_id':query['video_id'],'track_id':query['track_id'],'query':query['crop'],
                    'gallery':[q['crop'] for q in gallery],'gallery_track_ids':[q['track_id'] for q in gallery]})
        save(a.output/'calibration_queries.json',evals)
        selection=[]
        for identity in sorted((i for i in identities if i['subset']=='train'),key=lambda i:hashlib.sha256((i['video_id']+'|'+str(i['track_id'])).encode()).hexdigest())[:12]:
            seq=[records[i] for i in identity['indices']]; selection.append([seq[0],seq[len(seq)//2],seq[-1]])
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15); sheet=Image.new('RGB',(128*12,296*3),'white'); draw=ImageDraw.Draw(sheet)
        for col,seq in enumerate(selection):
            for row,r in enumerate(seq):
                x=col*128; y=row*296; sheet.paste(Image.open(r['crop']),(x,y+40)); draw.text((x+2,y+2),f'id{r["track_id"]} f{r["frame_id"]}',font=font,fill='black')
        sheet.save(a.output/'train_identity_review.jpg',quality=94)
        save(a.output/'verification.json',{'crops':dict(counts),'identities':len(identities),'calibration_queries':len(evals),'small_boxes_skipped':skipped_small,
            'fixed_input':[256,128],'negative_sampling':'within same video only; no cross-video identity assumptions',
            'dev_or_holdout_used':False,'training_runs':0,'identity_sheet_selection':'SHA256 video|track_id, first12 train identities, first/middle/last',
            'source_hashes':{str(p):sha(p) for p in [a.input/'gt.jsonl',a.images/'frames.jsonl',pathlib.Path(__file__)]}})
        proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','images','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
