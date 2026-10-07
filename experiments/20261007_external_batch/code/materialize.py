"""Direct publisher acquisition on server, verified against locally pinned native hashes."""
import argparse,json,time,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from acquire import fetch,sha,dump,now
EXP=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',required=True);a=ap.parse_args()
    assert a.run.replace('_','').isalnum();out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False)
    start,timer=now(),time.perf_counter();dump(out/'run_status.json',dict(status='running',started_at=start))
    try:
        inv=json.loads((EXP/'source_inventory.json').read_text());expected=json.loads((EXP/'analysis/native_video_receipts.json').read_text())
        by_id={r['test_id']:r for r in expected['videos']};rows=[]
        def one(row):
            i=row['test_id'];data=a.root/'datasets/openttgames'/('test_'+str(i));data.mkdir(parents=True,exist_ok=True)
            meta={k:row['markup'][k] for k in ['url','bytes','etag','last_modified','content_type']}
            markup=fetch(meta,data/('test_'+str(i)+'.zip'));assert markup['sha256']==row['markup']['sha256'],'Author markup differs'
            video=fetch(row['video'],data/('test_'+str(i)+'.mp4'));assert video['sha256']==by_id[i]['acquisition']['sha256'],'Author native media differs'
            return dict(test_id=i,markup=markup,video=video)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks={pool.submit(one,r):r['test_id'] for r in inv['videos']}
            for f in as_completed(tasks):
                row=f.result();rows.append(row);dump(out/('test_'+str(row['test_id'])+'.json'),row);print('verified native',row['test_id'],flush=True)
        dump(out/'receipt.json',dict(videos=sorted(rows,key=lambda r:r['test_id'])))
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=start,finished_at=now(),elapsed_seconds=time.perf_counter()-timer))
    except Exception as e:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=start,finished_at=now(),error=repr(e)));raise
if __name__=='__main__':main()
