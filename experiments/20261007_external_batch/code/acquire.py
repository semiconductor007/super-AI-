"""Acquire all six remaining publisher tests; no model use or score-based selection."""
import argparse, hashlib, json, time, urllib.request, zipfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
EXP=Path(__file__).resolve().parents[1]
IDS=[1,3,4,5,6,7]
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def head(url):
    with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=60) as r:
        return dict(url=url,bytes=int(r.headers['Content-Length']),etag=r.headers.get('ETag'),last_modified=r.headers.get('Last-Modified'),content_type=r.headers.get('Content-Type'))
def fetch(meta,p):
    if p.exists():
        assert p.stat().st_size==meta['bytes'], 'Existing raw file size differs'
        return dict(**meta,path=str(p),sha256=sha(p),reused=True)
    partial=p.with_suffix(p.suffix+'.partial')
    tag=p.with_suffix(p.suffix+'.partial.json')
    if tag.exists():assert json.loads(tag.read_text())==meta, 'Resume metadata changed'
    else:
        assert not partial.exists(), 'Unidentified partial file; refuse resume'
        dump(tag,meta)
    offset=partial.stat().st_size if partial.exists() else 0
    assert offset<=meta['bytes']
    if offset<meta['bytes']:
        headers={'User-Agent':'team-external-validation'}
        if offset:headers['Range']='bytes='+str(offset)+'-'
        if offset and meta['etag']:headers['If-Range']=meta['etag']
        with urllib.request.urlopen(urllib.request.Request(meta['url'],headers=headers),timeout=60) as r:
            if offset:
                assert r.status==206 and r.headers.get('Content-Range','').startswith('bytes '+str(offset)+'-'), 'Resume range not honored; keep partial'
            if meta['etag'] and r.headers.get('ETag'):assert meta['etag']==r.headers['ETag']
            with partial.open('ab' if offset else 'xb') as f:
                for b in iter(lambda:r.read(2**20),b''):
                    offset+=f.write(b)
                    if offset//(128*2**20)!=(offset-len(b))//(128*2**20):print(p.name,offset,'bytes',flush=True)
    assert partial.stat().st_size==meta['bytes'],'Incomplete download; partial retained'
    partial.rename(p)
    return dict(**meta,path=str(p),sha256=sha(p),reused=False)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',required=True);ap.add_argument('--mode',choices=['markup','videos'],required=True)
    a=ap.parse_args();assert a.run.replace('_','').isalnum()
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False)
    started,timer=now(),time.perf_counter();dump(out/'run_status.json',dict(status='running',started_at=started,mode=a.mode))
    try:
        if a.mode=='markup':
            inventory=EXP/'source_inventory.json';assert not inventory.exists(),'Inventory already fixed'
            def one(i):
                data=a.root/'datasets/openttgames'/('test_'+str(i));data.mkdir(parents=True,exist_ok=True)
                base='https://lab.osai.ai/datasets/openttgames/data/test_'+str(i)
                video=head(base+'.mp4');markup=fetch(head(base+'.zip'),data/('test_'+str(i)+'.zip'))
                with zipfile.ZipFile(Path(markup['path'])) as z:
                    events=json.loads(z.read('events_markup.json'));ball=json.loads(z.read('ball_markup.json'))
                bounces=sorted(int(k) for k,v in events.items() if v=='bounce')
                invalid=[k for k in bounces if not isinstance(ball.get(str(k)),dict) or not (0<=ball[str(k)].get('x',-1)<1920 and 0<=ball[str(k)].get('y',-1)<1080)]
                return dict(test_id=i,video=video,markup=markup,event_counts=dict(Counter(events.values())),ball_entries=len(ball),bounce_frames=bounces,invalid_native_bounce_coordinates=invalid)
            rows=[]
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures={pool.submit(one,i):i for i in IDS}
                for f in as_completed(futures):
                    row=f.result();rows.append(row);print('test_'+str(row['test_id']),row['event_counts'],'missing/invalid:',len(row['invalid_native_bounce_coordinates']),flush=True)
            doc=dict(created_at=now(),selection='All remaining publisher test videos [1,3,4,5,6,7]; exclude already inspected test_2 from new confirmatory aggregate.',
                     videos=sorted(rows,key=lambda r:r['test_id']),source='https://lab.osai.ai/',licence='CC BY-NC-SA 4.0; local research validation, no training/submission use',
                     pretrained_overlap='UNKNOWN',independent_match_groups='UNKNOWN; static side-view dataset, not six proved independent matches',model_predictions_seen=False)
            dump(inventory,doc);dump(out/'inventory.json',doc)
            result=dict(videos=6,bounces=sum(len(r['bounce_frames']) for r in rows),invalid_bounce_coordinates=sum(len(r['invalid_native_bounce_coordinates']) for r in rows),raw_video_bytes=sum(r['video']['bytes'] for r in rows))
        else:
            inv=json.loads((EXP/'source_inventory.json').read_text());rows=[]
            def one(row):
                i=row['test_id'];data=a.root/'datasets/openttgames'/('test_'+str(i))
                receipt=fetch(row['video'],data/('test_'+str(i)+'.mp4'))
                import av
                with av.open(str(data/('test_'+str(i)+'.mp4'))) as c:
                    s=c.streams.video[0]
                    probe=dict(width=s.width,height=s.height,fps=str(s.average_rate),frames=s.frames,duration_seconds=float(s.duration*s.time_base),time_base=str(s.time_base))
                return dict(test_id=i,acquisition=receipt,probe=probe)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures={pool.submit(one,r):r['test_id'] for r in inv['videos']}
                for f in as_completed(futures):
                    row=f.result();rows.append(row);dump(out/('test_'+str(row['test_id'])+'.json'),row);print('complete',row['test_id'],row['probe'],flush=True)
            dump(EXP/'analysis/native_video_receipts.json',dict(videos=sorted(rows,key=lambda r:r['test_id']),model_predictions_seen=False))
            result=dict(videos=6,raw_video_bytes=sum(r['acquisition']['bytes'] for r in rows))
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,mode=a.mode,results=result,GPU_runs=0,training_runs=0,server_connected=False))
        print(json.dumps(result,indent=2))
    except Exception as e:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=started,finished_at=now(),error=repr(e),mode=a.mode));raise
if __name__=='__main__':main()
