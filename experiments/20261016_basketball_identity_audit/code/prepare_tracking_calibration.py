"""Expose the pre-fixed six training calibration games as continuous MOT input, preserving GT."""
import argparse,datetime,hashlib,json,os,pathlib,sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        original=json.loads((a.train/'manifest.json').read_text(encoding='utf-8'))
        assert original['name']=='basketball-internal-train'
        crops=[json.loads(s) for s in (a.reid_data/'crops.jsonl').read_text(encoding='utf-8').splitlines()]
        games={r['game'] for r in crops if r['subset']=='val'}; fit={r['game'] for r in crops if r['subset']=='train'}
        assert len(games)==6 and len(fit)==18 and not games.intersection(fit)
        videos=[]
        for v in original['videos']:
            if v['game'] not in games: continue
            target=(a.train/v['path']).resolve(); assert target.is_file()
            videos.append({**v,'path':os.path.relpath(target,a.output.resolve()).replace('\\','/')})
        assert len(videos)==12 and sum(v['n_frames'] for v in videos)==9000
        ids={v['video_id'] for v in videos}; count=0; nonempty=set()
        with (a.output/'gt.jsonl').open('x',encoding='utf-8') as output:
            with (a.train/'gt.jsonl').open(encoding='utf-8') as source:
                for line in source:
                    r=json.loads(line)
                    if r['video_id'] in ids:
                        output.write(line); count+=1; nonempty.add((r['video_id'],r['frame_id']))
        manifest={'name':'basketball-train-calibration-tracking','videos':videos,
            'scope':'Original six train-side calibration games; not independent holdout; selected before current model predictions',
            'source_archive_sha256':original['source_archive_sha256'],'source_manifest_sha256':sha(a.train/'manifest.json'),
            'source_GT_sha256':sha(a.train/'gt.jsonl'),'selection_crops_sha256':sha(a.reid_data/'crops.jsonl'),
            'counts':{'games':6,'videos':12,'frames':9000,'boxes':count,'empty_frames':9000-len(nonempty)}}
        save(a.output/'manifest.json',manifest)
        save(a.output/'verification.json',{'original_dev_or_holdout_used':False,'original_GT_unchanged':True,
            'counts':manifest['counts'],'games':sorted(games),'GT_sha256':sha(a.output/'gt.jsonl'),
            'manifest_sha256':sha(a.output/'manifest.json'),'scope':manifest['scope']})
        print(json.dumps(manifest['counts'],indent=2),flush=True); proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['train','reid-data','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
