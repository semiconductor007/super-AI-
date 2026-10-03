"""Check every frame/reference, package coverage and originals, then zip delivery."""
import argparse
import concurrent.futures
import hashlib
import json
import zipfile
from pathlib import Path
from build_packages import ROOT,EXP,digest,dump

def jsdata(path):return json.loads(path.read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('delivery',type=Path);args=p.parse_args()
    manifest=json.loads((args.delivery/'分工清单.json').read_text(encoding='utf-8'))
    inv=json.loads((ROOT/'experiments/20261003_event_pilot/analysis/dataset_inventory.json').read_text(encoding='utf-8'));rows={c['clip_id']:c for c in inv['clips']}
    seen=set();frames=0
    for a in manifest['assignments']:
        pack=args.delivery/a['path'];data=jsdata(pack/'data.js');assert data['inventory_sha256']==manifest['inventory_sha256']
        assert len(data['clips'])==a['clips'];proposals=jsdata(pack/'proposals.js');assert proposals['package_id']==data['package_id']
        assert {c['clip_id'] for c in proposals['clips']}==set(a['clip_ids'])
        assert (pack/'开始标注.html').read_text(encoding='utf-8')==(EXP/'code/team_index.html').read_text(encoding='utf-8').replace('首批6段只是试用样例，先完成一段即可。',f"本包为第{a['owner']}份，共{a['clips']}段，由{a['owner']}初标、{a['reviewer']}复核。每次结束请导出JSON。").replace('<title>触台与击球逐帧标注</title>',f"<title>第{a['owner']}份 · 触台与击球标注</title>")
        assert (pack/'team_workflow.js').read_bytes()==(EXP/'code/team_workflow.js').read_bytes()
        for c in data['clips']:
            cid=c['clip_id'];assert cid not in seen;seen.add(cid);r=rows[cid]
            assert digest(pack/c['video'])==r['video_sha256'];assert len(c['frames'])==r['decoded_frames']
            for i,f in enumerate(c['frames']):
                assert f['frame_id']==i and abs(f['timestamp']-r['timestamps_seconds'][i])<1e-8
                image=pack/f['image'];assert image.is_file() and image.stat().st_size>0;frames+=1
            windows=next(p['windows'] for p in proposals['clips'] if p['clip_id']==cid)
            for w in windows:assert 0<=w['start_frame_id']<=w['end_frame_id']<len(c['frames'])
        print(f"verified {a['owner']}: {a['clips']} clips, {a['frames']} frames",flush=True)
    assert seen==set(rows) and frames==23690
    original=ROOT/'experiments/20261003_event_pilot/labels/event-labels-20261003-1790961929461.json'
    assert digest(args.delivery/'A_标注包/此前首段初标原文件.json')==digest(original)
    first=jsdata(args.delivery/'A_标注包/seed.js')['clips'][0];assert first['clip_id']=='00__00_001' and len(first['events'])==18
    def archive(a):
        pack=args.delivery/a['path'];out=args.delivery/(a['path']+'.zip')
        if out.exists():raise FileExistsError(out)
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for f in sorted(pack.rglob('*')):
                if f.is_file():z.write(f,str(Path(pack.name)/f.relative_to(pack)))
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None
            assert len(z.namelist())==sum(f.is_file() for f in pack.rglob('*'))
        receipt=dict(owner=a['owner'],reviewer=a['reviewer'],clips=a['clips'],frames=a['frames'],archive_name=out.name,bytes=out.stat().st_size,sha256=digest(out),zip_crc_passed=True)
        print(json.dumps(receipt,ensure_ascii=False),flush=True);return receipt
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(archive,manifest['assignments']))
    check=dict(total_clips=len(seen),total_frames=frames,no_duplicates=True,all_original_video_hashes_match=True,all_frame_timestamps_match=True,prior_first_clip_preserved=True,all_zip_crc_passed=True,archives=receipts)
    dump(args.delivery/'压缩包核验.json',check);dump(EXP/'analysis/delivery_verification.json',check)
    print('All five delivery archives verified.',flush=True)

if __name__=='__main__':main()
