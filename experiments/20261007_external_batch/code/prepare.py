"""Convert complete videos using the fixed pilot sampling/encoding convention."""
import argparse, json, time, zipfile
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from fractions import Fraction
from datetime import datetime
from zoneinfo import ZoneInfo
from acquire import sha,dump
EXP=Path(__file__).resolve().parents[1]
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def half_up(x):return (2*x.numerator+x.denominator)//(2*x.denominator)
def convert(root,row,receipt,out,decode_threading='AUTO'):
    import av
    started,timer=now(),time.perf_counter()
    i=row['test_id'];vid='opentt_test'+str(i)+'_25fps';data=root/'datasets/openttgames'/('test_'+str(i))
    original=data/('test_'+str(i)+'.mp4');markup=data/('test_'+str(i)+'.zip')
    assert sha(original)==receipt['acquisition']['sha256'] and sha(markup)==row['markup']['sha256']
    native_n=receipt['probe']['frames'];assert native_n>0
    target_n=(native_n*25+119)//120
    chosen={min(half_up(Fraction(k*120,25)),native_n-1):k for k in range(target_n)}
    assert len(chosen)==target_n
    prepared=data/'prepared25_batch_v1';prepared.mkdir(exist_ok=False);(prepared/'videos').mkdir()
    dest=prepared/'videos'/(vid+'.mp4');mapping=[];received=0
    with av.open(str(original)) as source,av.open(str(dest),'w') as target:
        native=source.streams.video[0]
        assert native.average_rate==120 and native.frames==native_n and (native.width,native.height)==(1920,1080)
        native.thread_count=4;native.thread_type=decode_threading
        stream=target.add_stream('libx264',rate=25);stream.width=1920;stream.height=1080;stream.pix_fmt='yuv420p'
        stream.options={'crf':'16','preset':'fast'};stream.codec_context.thread_count=4
        for fid,frame in enumerate(source.decode(native)):
            received+=1
            if received%12000==0:print('converting',i,received,'of',native_n,'native frames',flush=True)
            assert frame.pts is not None and Fraction(frame.pts)*frame.time_base==Fraction(fid,120),'Native timestamp grid mismatch'
            if fid not in chosen:continue
            k=chosen[fid];mapping.append(dict(frame_id=k,seconds=k/25,source_frame_id=fid,source_seconds=fid/120,sample_offset_seconds=float(Fraction(fid,120)-Fraction(k,25))))
            frame.pts=k;frame.time_base=Fraction(1,25)
            for packet in stream.encode(frame):target.mux(packet)
        for packet in stream.encode():target.mux(packet)
    assert received==native_n and len(mapping)==target_n
    verified=0
    with av.open(str(dest)) as check:
        s=check.streams.video[0];assert s.average_rate==25 and (s.width,s.height)==(1920,1080)
        s.thread_count=4;s.thread_type=decode_threading
        for k,frame in enumerate(check.decode(s)):
            assert Fraction(frame.pts)*frame.time_base==Fraction(k,25)
            verified+=1
    assert verified==target_n
    with zipfile.ZipFile(markup) as z:
        events=json.loads(z.read('events_markup.json'));ball=json.loads(z.read('ball_markup.json'))
    gt=[];lineage=[]
    for native_fid in row['bounce_frames']:
        assert 0<=native_fid<native_n
        target_fid=min(half_up(Fraction(native_fid*25,120)),target_n-1)
        pos=ball.get(str(native_fid));valid=native_fid not in row['invalid_native_bounce_coordinates']
        g=dict(video_id=vid,frame_id=target_fid,x=pos['x'] if valid else None,y=pos['y'] if valid else None,valid=valid)
        gt.append(g);lineage.append(dict(native_frame_id=native_fid,target_frame_id=target_fid,valid_spatial=valid,
                                        original_ball_annotation=pos,temporal_quantization_seconds=float(Fraction(target_fid,25)-Fraction(native_fid,120)),
                                        position_source='Unchanged native bounce coordinates; unavailable remains null, no interpolation'))
    assert sum(not r['valid'] for r in gt)==len(row['invalid_native_bounce_coordinates'])
    (prepared/'landings.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in gt),encoding='utf-8',newline='\n')
    dump(prepared/'frame_map.json',mapping);dump(prepared/'gt_lineage.json',lineage)
    entry=dict(video_id=vid,path='videos/'+vid+'.mp4',angle='external_side_view',fps=25,width=1920,height=1080,n_frames=target_n,
               n_valid_landings=sum(r['valid'] for r in gt),n_all_bounces=len(gt))
    dump(prepared/'manifest.json',dict(name='openttgames_test'+str(i)+'_external25_batch_v1',videos=[entry]))
    result=dict(test_id=i,prepared_path=str(prepared.relative_to(root)).replace('\\','/'),manifest_entry=entry,
                native_frames_verified=received,prepared_frames_verified=verified,source_video_sha256=sha(original),source_markup_sha256=sha(markup),
                prepared_hashes={str(p.relative_to(root)).replace('\\','/'):sha(p) for p in sorted(prepared.rglob('*')) if p.is_file()},
                max_sample_offset_seconds=max(abs(r['sample_offset_seconds']) for r in mapping),
                max_gt_quantization_seconds=max(abs(r['temporal_quantization_seconds']) for r in lineage),
                duplicate_gt_target_frames=target_duplicates(gt),encoder='libx264 yuv420p CRF16 preset fast; no audio',
                missing_spatial_gt=sum(not r['valid'] for r in gt),GT_interpolation=False,model_predictions_seen=False,
                started_at=started,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,
                av_version=av.__version__,av_library_versions=av.library_versions,decode_threading=decode_threading)
    dump(out/('test_'+str(i)+'.json'),result);print('prepared',i,target_n,'frames',len(gt),'bounces',flush=True)
    return result
def target_duplicates(gt):
    from collections import Counter
    return {str(f):c for f,c in Counter(r['frame_id'] for r in gt).items() if c>1}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',required=True);ap.add_argument('--receipt-destination',type=Path);ap.add_argument('--decode-threading',choices=['AUTO','SLICE'],default='AUTO');ap.add_argument('--reuse-receipts',type=Path);ap.add_argument('--workers',type=int,choices=[1,2],default=1)
    a=ap.parse_args();assert a.run.replace('_','').isalnum()
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False)
    start,timer=now(),time.perf_counter();dump(out/'run_status.json',dict(status='running',started_at=start))
    try:
        inventory=json.loads((EXP/'source_inventory.json').read_text())
        receipts=json.loads((EXP/'analysis/native_video_receipts.json').read_text());by_id={r['test_id']:r for r in receipts['videos']}
        rows=[];pending=[]
        for row in inventory['videos']:
            previous=a.reuse_receipts/('test_'+str(row['test_id'])+'.json') if a.reuse_receipts else None
            if previous and previous.exists():
                result=json.loads(previous.read_text());i=row['test_id']
                assert result['source_video_sha256']==by_id[i]['acquisition']['sha256'] and result['source_markup_sha256']==row['markup']['sha256']
                for rel,want in result['prepared_hashes'].items():assert sha(a.root/rel)==want,'Reused complete artifact changed'
                rows.append(result);dump(out/('test_'+str(i)+'.json'),result);print('reused complete',i,flush=True)
            else:pending.append(row)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            tasks={pool.submit(convert,a.root,row,by_id[row['test_id']],out,a.decode_threading):row['test_id'] for row in pending}
            for f in as_completed(tasks):rows.append(f.result())
        rows.sort(key=lambda r:r['test_id'])
        input_root=a.root/'datasets/openttgames/remaining6_prepared25_batch_v1';input_root.mkdir(exist_ok=False)
        # Relative paths reference each verified media once; no repeated media copying.
        entries=[];gt=[]
        for row in rows:
            e=dict(row['manifest_entry']);e['path']='../test_'+str(row['test_id'])+'/prepared25_batch_v1/'+e['path'];entries.append(e)
            gt.extend(json.loads(s) for s in (a.root/row['prepared_path']/'landings.jsonl').read_text().splitlines())
        dump(input_root/'manifest.json',dict(name='openttgames_remaining6_external25_batch_v1',videos=entries))
        (input_root/'landings.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in gt),encoding='utf-8',newline='\n')
        aggregate=dict(prepared_input=str(input_root.relative_to(a.root)).replace('\\','/'),videos=rows,
                       manifest_sha256=sha(input_root/'manifest.json'),gt_sha256=sha(input_root/'landings.jsonl'),
                       frames=sum(r['prepared_frames_verified'] for r in rows),all_bounces=len(gt),valid_spatial_bounces=sum(r['valid'] for r in gt),
                       media_bytes=sum((a.root/r['prepared_path']/'videos'/r['manifest_entry']['path'].split('/')[-1]).stat().st_size for r in rows),
                       sample_grid='Nearest source timestamp on complete25 FPS grid; tie later; source and GT clamped only at end of clip',GPU_runs=0,training_runs=0)
        dump(a.receipt_destination or EXP/'analysis/preparation_receipt.json',aggregate)
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=start,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,frames=aggregate['frames'],all_bounces=len(gt),valid_spatial_bounces=aggregate['valid_spatial_bounces']))
        print(json.dumps({k:v for k,v in aggregate.items() if k!='videos'},indent=2))
    except Exception as e:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=start,finished_at=now(),error=repr(e)));raise
if __name__=='__main__':main()
