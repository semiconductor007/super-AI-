"""Full frozen A0 lifecycle on training/proxy clips, including table and wrists.

Offline experiment helper, not a replacement for the official run.py harness.
All inputs to TCN are these actual detector outputs, never annotation ball xy.
"""
import argparse,os,sys,time
import numpy as np
from common import EXP,ROOT,check_sources,dump,now,read,resolve_video,run_path,sha,verified_inputs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);a=parser.parse_args()
    out=run_path(a.run);out.mkdir(parents=True,exist_ok=False)
    started=now();timer=time.perf_counter();done=[]
    dump(out/'run_status.json',dict(status='preflight',pid=os.getpid(),started_at=started,completed_clips=0))
    try:
        protocol,training,holdout,inventory=verified_inputs();lock=check_sources()
        rows={r['clip_id']:r for r in read(ROOT/protocol['label_source'])['clips']}
        required=sorted({r['clip_id'] for r in training+holdout})
        inv={r['clip_id']:r for r in inventory}
        videos={cid:resolve_video(ROOT,rows[cid],inv[cid]) for cid in required}
        if os.environ.get('TABLE_CONTACT_MODE') not in (None,'independent_wrists'):
            raise ValueError('Unexpected TABLE_CONTACT_MODE override; resolve before running')
        import av,torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        sys.path.insert(0,str(ROOT/'participant/pingpang'))
        from core.types import RunContext,VideoMeta
        from participant.contact_lazy_v3.solution import Solution
        context=RunContext(input_dir=str(ROOT),output_dir=str(out),decoder='cpu')
        solution=Solution();solution.prepare(context);setup=time.perf_counter()-timer
        dump(out/'identity.json',dict(protocol_sha256=sha(EXP/'protocol.json'),source_lock_sha256=sha(EXP/'analysis/source_lock.json'),frozen_sources=lock,weights=context.info['config'],effective_context=context.info,required_clip_ids=required,decoder='PyAV CPU RGB',official_harness=False))
        for cid in required:
            row=rows[cid];pts=[];predictions=[];clip_timer=time.perf_counter()
            meta=VideoMeta(video_id=cid,path=videos[cid].relative_to(ROOT).as_posix(),angle='training',fps=int(round(1/np.median(np.diff(row['timestamps_seconds'])))),width=row['width'],height=row['height'],n_frames=row['frames'])
            solution.reset(meta)
            with av.open(str(videos[cid])) as container:
                stream=container.streams.video[0];stream.thread_count=2
                if (stream.width,stream.height)!=(meta.width,meta.height):raise ValueError('Native size mismatch: '+cid)
                for fid,frame in enumerate(container.decode(stream)):
                    if frame.pts is None:raise ValueError('Missing PTS: '+cid)
                    pts.append(float(frame.pts*frame.time_base))
                    predictions.extend(solution.process_frame(frame.to_ndarray(format='rgb24'),dict(video_id=cid,frame_id=fid,pts=pts[-1],width=meta.width,height=meta.height)))
            predictions.extend(solution.finish_video(meta));torch.cuda.synchronize()
            if len(pts)!=meta.n_frames or not np.allclose(pts,row['timestamps_seconds'],atol=1e-7,rtol=0):raise ValueError('Dense original PTS mismatch: '+cid)
            if [r['frame_id'] for r in solution.track]!=list(range(meta.n_frames)):raise ValueError('Compressed track: '+cid)
            diagnostic=read(out/'diagnostics'/f'{cid}_events.json')
            value=dict(clip_id=cid,video_sha256=row['video_sha256'],actual_video_path=meta.path,width=meta.width,height=meta.height,timestamps_seconds=pts,track=solution.track,table_bounds=diagnostic['diagnostics']['table_bounds'],baseline_predictions=[dict(kind=1,frame=int(e.frame_id),x=float(e.x),y=float(e.y)) for e in predictions],input_source='actual_frozen_A0_ball_table_pose_no_annotation_positions',full_lifecycle_seconds=time.perf_counter()-clip_timer)
            path=out/(cid+'.json');dump(path,value)
            done.append(dict(clip_id=cid,path=path.name,sha256=sha(path),frames=meta.n_frames,visible_frames=sum(r['visible'] for r in solution.track),table_known=value['table_bounds'] is not None,elapsed_seconds=value['full_lifecycle_seconds']))
            dump(out/'run_status.json',dict(status='running',pid=os.getpid(),started_at=started,completed_clips=len(done),total_clips=len(required)))
            print(cid,len(done),len(required),round(value['full_lifecycle_seconds'],2),flush=True)
        dump(out/'index.json',dict(status='ok',protocol_sha256=sha(EXP/'protocol.json'),source_lock_sha256=sha(EXP/'analysis/source_lock.json'),identity_sha256=sha(out/'identity.json'),clips=done,input_source='actual_frozen_A0_ball_table_pose_no_annotation_positions'))
        elapsed=time.perf_counter()-timer
        dump(out/'run_status.json',dict(status='ok',exit_code=0,pid=os.getpid(),started_at=started,finished_at=now(),completed_clips=len(done),frames=sum(r['frames'] for r in done),elapsed_seconds=elapsed,setup_seconds=setup,throughput_note='Internal training-video CPU decode lifecycle; not official full pipeline FPS'))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,pid=os.getpid(),started_at=started,finished_at=now(),completed_clips=len(done),error=repr(exc)));raise
if __name__=='__main__':main()
