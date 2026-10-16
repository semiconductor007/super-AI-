"""Offline full-parent feature collection on explicit canonical training images."""
import argparse,hashlib,io,json,sys,time,zipfile,os
from pathlib import Path
from common import ROOT,EXP,TASK,VERSION,read,dump,sha,now

def local_events(video,frames):
    available=set(frames);offset=frames[0];events=[];excluded=[]
    for e in video['events']:
        bag=e['canonical_frames']
        if not available.intersection(bag):continue
        if not set(bag)<=available:
            excluded.append(dict(event_id=e['event_id'],reason='event_bag_crosses_missing_image_gap'));continue
        q=dict(e);q['canonical_frames']=[f-offset for f in bag];events.append(q)
    return events,[f-offset for f in video['unknown_frames'] if f in available],excluded

def native_bytes(v):
    for path in [ROOT/v['video_path'],ROOT/'datasets'/v['video_path']]:
        if path.exists():
            b=path.read_bytes()
            if hashlib.sha256(b).hexdigest()!=v['video_sha256']:raise ValueError('Native video changed')
            return b
    from common import ARCHIVE
    choices=[ARCHIVE,ROOT/'pp_train_data.zip',ROOT/'datasets/pp_train_data.zip']
    for path in choices:
        if path.exists():
            with zipfile.ZipFile(path) as z:b=z.read(v['video_path'])
            if hashlib.sha256(b).hexdigest()!=v['video_sha256']:raise ValueError('Archived video changed')
            return b
    raise FileNotFoundError('Original training video/ZIP: '+v['video_path'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--trt-cache',type=Path,required=True);a=ap.parse_args()
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now(),pid=os.getpid(),completed_videos=0,completed_segments=0)
    dump(out/'run_status.json',state);solution=None;segments=[];predictions=[]
    try:
        import av,numpy as np,cv2,torch
        sys.path.insert(0,str(TASK))
        from core.types import RunContext,VideoMeta
        from participant.event_verifier_v001.training_adapter import Solution
        from participant.event_verifier_v001.book import replay,candidate_book
        from participant.event_verifier_v001.features import make_features,NAMES
        protocol=read(EXP/'protocol.json');lock=read(EXP/'analysis/source_lock.json')
        for rel,h in lock['files'].items():
            if sha(EXP/rel)!=h:raise ValueError('Frozen source changed: '+rel)
        data=read(EXP/'prepared/dataset.json')
        if sha(EXP/'prepared/dataset.json')!=protocol['dataset_sha256']:raise ValueError('Prepared inputs changed')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        cv2.setNumThreads(1);torch.set_num_threads(4)
        cache=a.trt_cache.resolve(strict=True)
        if not list(cache.rglob('*.engine')):raise ValueError('Warm official TensorRT cache required')
        (out/'trt_cache').symlink_to(cache,target_is_directory=True)
        context=RunContext(str(ROOT),str(out),'cpu');solution=Solution();solution.prepare(context)
        dump(out/'identity.json',dict(protocol_sha256=sha(EXP/'protocol.json'),source_lock_sha256=sha(EXP/'analysis/source_lock.json'),
            context=context.info,decoder='PyAV CPU RGB, nearest original PTS, explicit 25Hz canonical sampling and 1080p INTER_LINEAR resize',
            inference_scope='Offline training feature collection; not official score/FPS',engine_hashes={p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')}))
        for video in data['videos']:
            vid=video['video_id'];b=native_bytes(video);wanted={}
            for s,frames in enumerate(video['continuous_segments']):
                for f in frames:wanted.setdefault(video['mapping'][f]['native_frame_id'],[]).append((s,f))
            active=None;processed=0;original_pts=[]
            with av.open(io.BytesIO(b)) as container:
                stream=container.streams.video[0];stream.thread_count=2
                if (stream.width,stream.height)!=(video['width'],video['height']):raise ValueError('Native dimensions changed')
                for native_id,frame in enumerate(container.decode(stream)):
                    if frame.pts is None:raise ValueError('Missing original PTS')
                    original_pts.append(float(frame.pts*frame.time_base))
                    assignments=wanted.get(native_id,[])
                    if not assignments:continue
                    rgb=cv2.resize(frame.to_ndarray(format='rgb24'),(1920,1080),interpolation=cv2.INTER_LINEAR)
                    for s,f in assignments:
                        fs=video['continuous_segments'][s];seg_id=vid+'__s'+str(s).zfill(3);local=f-fs[0]
                        if active!=s:
                            if active is not None:raise ValueError('Previous segment unfinished')
                            meta=VideoMeta(seg_id,video['video_path'],'training',25,1920,1080,len(fs));solution.reset(meta);active=s;processed=0
                        if local!=processed:raise ValueError('Canonical order mismatch')
                        emitted=solution.process_frame(rgb,dict(video_id=seg_id,frame_id=local,pts=local/25,width=1920,height=1080))
                        predictions.extend(dict(video_id=seg_id,**p.to_dict()) for p in emitted);processed+=1
                        if f==fs[-1]:
                            predictions.extend(dict(video_id=seg_id,**p.to_dict()) for p in solution.finish_video(meta))
                            d=solution.event_diagnostics;replay(d);x=make_features(d,len(fs));events,unknown,excluded=local_events(video,fs)
                            path=out/'features'/(seg_id+'.npz');path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,features=x)
                            dump(out/'features'/(seg_id+'_candidates.json'),candidate_book(d))
                            segments.append(dict(video_id=vid,segment_id=seg_id,canonical_offset=fs[0],frames=len(fs),path=path.relative_to(out).as_posix(),
                                sha256=sha(path),events=events,unknown_frames=unknown,excluded_events=excluded,
                                observed_frames=int(x[:,NAMES.index('observed')].sum()),parent_events=len(d['z_gap_v001']['final_output'])))
                            active=None;state['completed_segments']=len(segments)
                if active is not None:raise ValueError('Incomplete final segment')
            if len(original_pts)!=video['native_frames'] or not np.allclose(original_pts,video['native_times'],atol=1e-7,rtol=0):raise ValueError('Original PTS audit changed: '+vid)
            torch.cuda.synchronize();state['completed_videos']+=1;dump(out/'run_status.json',state);print(vid,state['completed_videos'],len(segments),flush=True)
        dump(out/'index.json',dict(status='ok',protocol_sha256=sha(EXP/'protocol.json'),features=NAMES,segments=segments,
            videos=state['completed_videos'],scope='Canonicalized training images with exact parent algorithms, no annotation XY inputs'))
        (out/'predictions.jsonl').write_bytes((''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in predictions)).encode())
        state.update(status='ok',exit_code=0,finished_at=now(),feature_frames=sum(s['frames'] for s in segments))
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        if solution is not None and getattr(solution,'pipeline',None) is not None:solution.pipeline.close()
        dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
