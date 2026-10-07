"""Measure source decode modes and verify decoded frame identities without model inference."""
import argparse,time,hashlib,json
from pathlib import Path
from acquire import dump
EXP=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--video',type=Path,required=True);a=ap.parse_args()
    import av
    rows=[]
    for mode in ['SLICE','AUTO']:
        start=time.perf_counter();h=hashlib.sha256();pts=[]
        with av.open(str(a.video)) as c:
            s=c.streams.video[0];s.thread_count=4;s.thread_type=mode
            for i,f in enumerate(c.decode(s)):
                h.update(f.to_ndarray(format='yuv420p').tobytes());pts.append([f.pts,str(f.time_base)])
                if i==119:break
        rows.append(dict(mode=mode,frames=len(pts),seconds=time.perf_counter()-start,packed_pixel_sha256=h.hexdigest(),PTS=pts))
    assert rows[0]['PTS']==rows[1]['PTS'] and rows[0]['packed_pixel_sha256']==rows[1]['packed_pixel_sha256']
    dump(EXP/'analysis/decode_thread_check.json',dict(status='ok',video=str(a.video),results=rows,
             scope='First120 native frames only; no model/GT use; conversion still requires whole-clip timestamp/count checks'))
    print(json.dumps([{k:v for k,v in r.items() if k!='PTS'} for r in rows],indent=2))
if __name__=='__main__':main()
