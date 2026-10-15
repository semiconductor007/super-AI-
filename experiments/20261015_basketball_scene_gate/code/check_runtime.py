"""Smoke-check normal prepare/reset/process with real unchanged ONNX, no sklearn."""
import argparse, json, pathlib, sys, time
import av, cv2, numpy as np
import onnxruntime as ort

def main(a):
    cv2.setNumThreads(1); a.output.mkdir(parents=True,exist_ok=False)
    # Same CPU execution setting as the existing capture, not the default ORT pool.
    original_session=ort.InferenceSession
    def session(*args,**kwargs):
        options=ort.SessionOptions(); options.intra_op_num_threads=4
        return original_session(*args,sess_options=options,**kwargs)
    ort.InferenceSession=session
    sys.path.insert(0,str(a.task_root.resolve()))
    from core.types import RunContext,VideoMeta
    from participant.bb_scene_gate_v1.solution import Solution
    from participant.bb_scene_gate_v1.forest import GateState
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev'
    v=manifest['videos'][0]; meta=VideoMeta.from_entry(v)
    context=RunContext(str(a.input),str(a.output),'cpu'); sol=Solution()
    t=time.perf_counter(); sol.prepare(context); prepare_sec=time.perf_counter()-t
    with av.open(str((a.input/v['path']).resolve())) as video:
        image=next(video.decode(video=0)).to_ndarray(format='rgb24')
    sol.reset(meta); tracks=sol.process_frame(image,{'frame_id':0})
    cache=json.loads(a.cache.open(encoding='utf-8').readline()); assert cache['frame_id']==0 and cache['video_id']==v['video_id']
    observed=sol.det.detect(image)
    assert np.array_equal(observed,np.asarray(cache['detections'],dtype=cache['dtype']).reshape(-1,5))
    previous=[json.loads(s) for s in (a.run/'G_gate_predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    expected=[r for r in previous if r['video_id']==v['video_id'] and r['frame_id']==0]
    assert [{'video_id':v['video_id'],**r.to_dict()} for r in tracks]==expected
    first=[t.to_dict() for t in tracks]; sol.reset(meta)
    assert [t.to_dict() for t in sol.process_frame(image,{'frame_id':0})]==first
    state=GateState(.5,3); assert [state.update(p) for p in [.1,.1,.1,.9]]==[True,True,False,True]
    assert 'sklearn' not in sys.modules
    report={'normal_prepare_reset_process':True,'real_first_frame_detector_matches_existing_cache':True,
        'real_first_frame_gated_tracks_match_replay':True,'video_reset_identical':True,
        'gate_state_known_answers':True,'sklearn_imported_at_runtime':False,
        'smoke_only_NOT_full_speed':True,'ORT_intra_op_threads':4,'backend':context.info,'prepare_sec':prepare_sec,'exit_code':0}
    (a.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache','run','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
