"""Freeze train-only fit/calibration games, sample image features and visual label audit."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys
import av, cv2, numpy as np
from PIL import Image,ImageDraw,ImageFont

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def runs(mask):
    result=[]; begin=None
    for i,x in enumerate([*mask,False]):
        if x and begin is None: begin=i
        if not x and begin is not None: result.append([begin,i-1]); begin=None
    return result
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_gate_v1.features import extract,FEATURE_VERSION
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-train' and len(manifest['videos'])==48
    counts={v['video_id']:np.zeros(v['n_frames'],dtype=int) for v in manifest['videos']}
    for line in (a.input/'gt.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(line); counts[r['video_id']][r['frame_id']]+=1
    assert sum(int((x==0).sum()) for x in counts.values())==4128
    games=sorted({v['game'] for v in manifest['videos']},key=lambda g:hashlib.sha256(('gate_cal_20261015|'+g).encode()).hexdigest())
    split={'seed':20261015,'method':'SHA256 gate_cal_20261015|game, first6 calibration, remaining18 fit; original train only',
        'fit_games':games[6:],'calibration_games':games[:6],'fit_sample_stride':5,'calibration_stride':1,
        'feature_version':FEATURE_VERSION,'model_spec':{'n_estimators':128,'max_depth':10,'min_samples_leaf':8,
            'max_features':'sqrt','class_weight':'balanced_subsample','random_state':20261015,'n_jobs':4},
        'calibration_spec':{'close_after_low_frames':3,'max_closed_positive_frame_fraction':.001,
            'max_closed_GT_box_fraction':.001,'threshold_grid_step':.005},
        'created_at':datetime.datetime.now().astimezone().isoformat(),
        'input_hashes':{str(p):sha(p) for p in [a.input/'manifest.json',a.input/'gt.jsonl',pathlib.Path(__file__),
            a.task_root/'participant/bb_scene_gate_v1/features.py']}}
    save(a.output/'train_protocol.json',split)
    intervals={vid:runs(list(c==0)) for vid,c in counts.items()}
    save(a.output/'empty_intervals.json',intervals)
    # Fixed positive/negative audit selection before any training or dev prediction.
    shots=[]; negative_games=set(); positive_games=set()
    ordered=sorted(manifest['videos'],key=lambda v:hashlib.sha256(('audit|'+v['video_id']).encode()).hexdigest())
    for v in ordered:
        vid=v['video_id']; c=counts[vid]; empty=intervals[vid]
        if empty and v['game'] not in negative_games and len(negative_games)<16:
            begin,end=max(empty,key=lambda z:z[1]-z[0]); f=(begin+end)//2
            shots.append({'video_id':vid,'frame_id':f,'GT_boxes':0,'label':'empty','interval':[begin,end]}); negative_games.add(v['game'])
        if v['game'] not in positive_games and len(positive_games)<16:
            nonempty=np.flatnonzero(c>0)
            if nonempty.size:
                f=int(nonempty[len(nonempty)//2]); shots.append({'video_id':vid,'frame_id':f,'GT_boxes':int(c[f]),'label':'nonempty'}); positive_games.add(v['game'])
    wanted=collections.defaultdict(dict)
    for i,s in enumerate(shots): s['index']=i; wanted[s['video_id']][s['frame_id']]=s
    X=[]; metadata=[]; decoded=[]
    audit=a.output/'audit'; audit.mkdir()
    for v in manifest['videos']:
        vid=v['video_id']; subset='calibration' if v['game'] in games[:6] else 'fit'; stride=1 if subset=='calibration' else 5
        n=0
        with av.open(str((a.input/v['path']).resolve())) as src:
            for f,frame in enumerate(src.decode(video=0)):
                if f%stride==0 or f in wanted[vid]:
                    rgb=frame.to_ndarray(format='rgb24')
                    if f%stride==0:
                        X.append(extract(rgb)); metadata.append({'video_id':vid,'game':v['game'],'frame_id':f,
                            'GT_boxes':int(counts[vid][f]),'label':int(counts[vid][f]>0),'subset':subset})
                    if f in wanted[vid]:
                        s=wanted[vid][f]; dest=audit/f'audit_{s["index"]:02d}.jpg'
                        Image.fromarray(rgb).resize((640,360)).save(dest,quality=90); s['path']=str(dest)
                n+=1
        assert n==v['n_frames']; decoded.append({'video_id':vid,'frames':n,'samples':(n+stride-1)//stride,'subset':subset})
        print('features',len(decoded),'/48',vid,subset,flush=True)
    np.savez_compressed(a.output/'features.npz',X=np.asarray(X,np.float32))
    with (a.output/'rows.jsonl').open('x',encoding='utf-8') as f:
        for r in metadata: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    save(a.output/'audit_samples.json',shots); save(a.output/'decode_verification.json',decoded)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for page in range((len(shots)+7)//8):
        group=shots[page*8:(page+1)*8]; canvas=Image.new('RGB',(1280,400*4),'white'); draw=ImageDraw.Draw(canvas)
        for j,s in enumerate(group):
            x=(j%2)*640; y=(j//2)*400; canvas.paste(Image.open(s['path']),(x,y+40))
            draw.text((x+8,y+5),f'#{s["index"]} {s["video_id"]} f{s["frame_id"]} GT={s["GT_boxes"]}',fill='black',font=font)
        canvas.save(audit/f'contact_{page+1:02d}.jpg',quality=90)
    save(a.output/'summary.json',{'status':'complete','frames_decoded':sum(d['frames'] for d in decoded),
        'sampled_frames':len(metadata),'feature_shape':list(np.asarray(X).shape),
        'fit_samples':sum(r['subset']=='fit' for r in metadata),'calibration_samples':sum(r['subset']=='calibration' for r in metadata),
        'positive_samples':sum(r['label'] for r in metadata),'empty_samples':sum(1-r['label'] for r in metadata),
        'audit_samples':len(shots),'training_runs':0,'dev_used':False,'holdout_used':False})

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); ap=argparse.ArgumentParser()
    for n in ['task-root','input','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    a=ap.parse_args(); main(a)
