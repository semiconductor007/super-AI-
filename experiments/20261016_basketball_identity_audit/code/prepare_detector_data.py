"""Prepare a detector pilot using original train only; preserve grouped calibration."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys
import av
from PIL import Image

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-train'
        groups=json.loads(a.groups.read_text(encoding='utf-8')); gt=collections.defaultdict(list)
        for s in (a.input/'gt.jsonl').read_text(encoding='utf-8').splitlines():
            r=json.loads(s); gt[r['video_id'],r['frame_id']].append(r)
        for subset in ['train','val']:
            for kind in ['images','labels']: (a.output/kind/subset).mkdir(parents=True)
        records=[]; checks=[]; counts=collections.Counter()
        for vi,v in enumerate(manifest['videos']):
            subset='val' if v['game'] in groups['calibration_games'] else 'train'; stride=30 if subset=='val' else 15; count=0
            with av.open(str((a.input/v['path']).resolve())) as video:
                for f,frame in enumerate(video.decode(video=0)):
                    count+=1
                    if f%stride or not gt[v['video_id'],f]: continue
                    stem=f'v{vi:02d}_f{f:04d}'; image_path=a.output/'images'/subset/(stem+'.jpg'); label_path=a.output/'labels'/subset/(stem+'.txt')
                    # Keep native dimensions. Training letterbox is a separate reproducible stage.
                    image=frame.to_image(); assert image.size==(v['width'],v['height']); image.save(image_path,quality=90)
                    lines=[]
                    for r in gt[v['video_id'],f]:
                        x1,y1,x2,y2=r['bbox']; w=v['width']; h=v['height']
                        assert 0<=x1<x2<=w and 0<=y1<y2<=h
                        lines.append(f'0 {(x1+x2)/2/w:.9f} {(y1+y2)/2/h:.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}')
                    label_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
                    records.append({'video_id':v['video_id'],'game':v['game'],'frame_id':f,'subset':subset,'boxes':len(lines),
                        'image':str(image_path),'image_sha256':sha(image_path),'label':str(label_path),'label_sha256':sha(label_path)})
                    counts[subset+'_images']+=1; counts[subset+'_boxes']+=len(lines)
            assert count==v['n_frames']; checks.append({'video_id':v['video_id'],'frames':count,'subset':subset})
            print('detector data',len(checks),'/48',v['video_id'],flush=True)
        assert set(r['game'] for r in records if r['subset']=='train').isdisjoint(r['game'] for r in records if r['subset']=='val')
        with (a.output/'frames.jsonl').open('x',encoding='utf-8') as f:
            for r in records: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        yaml='path: '+json.dumps(str(a.output.resolve()).replace('\\','/'))+'\ntrain: images/train\nval: images/val\nnames:\n  0: player\n'
        (a.output/'data.yaml').write_text(yaml,encoding='utf-8')
        save(a.output/'verification.json',{'counts':dict(counts),'videos':checks,'train_games':groups['fit_games'],'val_games':groups['calibration_games'],
            'fixed_stride_train':15,'fixed_stride_val':30,'empty_GT_frames_excluded':True,
            'empty_policy':'Do not train unlabelled replay/closeup persons as person-detector background; gate handles task output.',
            'ReID_caution':'GT identities are video-local. Do not treat game+track_id as verified global identities or cross-video identity classes.',
            'original_dev_and_holdout_used':False,'training_runs':0,
            'input_hashes':{str(p):sha(p) for p in [a.input/'manifest.json',a.input/'gt.jsonl',a.groups,pathlib.Path(__file__)]}})
        proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','groups','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
