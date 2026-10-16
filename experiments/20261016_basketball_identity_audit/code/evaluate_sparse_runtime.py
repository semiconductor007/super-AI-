"""Exercise the real sparse-linking lifecycle with frozen D1 detection replay and RGB."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys, time
import av, cv2, numpy as np
import standard_metrics as m

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state); started=time.perf_counter()
    try:
        manifest=read(a.input/'manifest.json')
        expected={'cal':('basketball-train-calibration-tracking',12,9000),'dev':('basketball-internal-dev',9,6750)}[a.scope]
        assert (manifest['name'],len(manifest['videos']),sum(v['n_frames'] for v in manifest['videos']))==expected
        assert read(a.reference/'process.json')['exit_code']==0
        prior=read(a.reference/'verification.json'); cache=a.reference/'detections.jsonl'
        assert sha(cache)==prior['cache_SHA']['detections.jsonl']
        ref_protocol=read(a.reference/'protocol.json')
        assert ref_protocol['model_sha256']=='680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645'
        assert ref_protocol['hashes'][str((a.input/'manifest.json').resolve())]==sha(a.input/'manifest.json')
        from core.types import VideoMeta,RunContext
        from validate import validate_predictions
        from participant.bb_tracklet_link_v1.solution import Solution
        from participant.bb_tracklet_link_v1.linker import link_tracklets
        sources=[pathlib.Path(__file__),a.input/'manifest.json',cache,a.reference/'predictions.jsonl',
                 a.task_root/'participant/configs/bb_tracklet_link_v1.json',
                 a.task_root/'participant/weights/osnet_x0_25_basketball_v1.onnx',
                 a.task_root/'participant/configs/bb_low_recovery_v1.json',
                 a.task_root/'participant/bb_reid_v1/embedder.py']
        for name in ['bb_tracklet_link_v1','bb_low_recovery_v1','bb_tracker_ablation_v1','bb_bytetrack_v1','bb_detector_finetuned_v1']:
            sources.extend((a.task_root/'participant'/name).glob('*.py'))
        frozen={str(p.resolve()):sha(p) for p in sources}
        config=read(a.task_root/'participant/configs/bb_tracklet_link_v1.json')
        save(a.output/'protocol.json',{'hashes':frozen,'scope':a.scope,'holdout_used':False,'GT_used_at_inference':False,
            'detector':'frozen D1 detections replayed; no new model inference','link_config':config,
            'not_full_inference_speed':True,'runtime_entry':'participant.bb_tracklet_link_v1.solution:Solution'})
        # Actual reset/process_frame/finish_video methods are used. D1 prepare is replaced only
        # because this run deliberately replays an already verified detector cache.
        from participant.bb_reid_v1.embedder import Embedder
        sol=Solution(); sol.config=read(a.task_root/'participant/configs/bb_low_recovery_v1.json')
        sol.link_config=config
        sol.embedder=Embedder(a.task_root/'participant/weights/osnet_x0_25_basketball_v1.onnx',threads=4)
        class CachedDetector:
            def __init__(self,stream): self.stream=stream; self.calls=0; self.expected=None
            def detect(self,image):
                row=json.loads(next(self.stream)); assert (row['video_id'],row['frame_id'])==self.expected
                assert image.shape[:2]==(row['height'],row['width']); self.calls+=1
                return np.asarray(row['detections'],dtype=row['dtype']).reshape(-1,5)
        baseline=m.group(m.rows(a.reference/'predictions.jsonl')); video_checks=[]; all_edges=[]; outputs=0
        predictions=a.output/'predictions.jsonl'
        with cache.open(encoding='utf-8') as stream,predictions.open('x',encoding='utf-8') as target:
            sol.det=CachedDetector(stream)
            for video in manifest['videos']:
                vid=video['video_id']; meta=VideoMeta.from_entry(video); sol.reset(meta); count=0; captured={}; start=time.perf_counter()
                original_extract=sol.bank.extract
                def observed_extract(embedder):
                    value=original_extract(embedder); captured['value']=value; return value
                sol.bank.extract=observed_extract
                with av.open(str((a.input/video['path']).resolve())) as source:
                    for fid,frame in enumerate(source.decode(video=0)):
                        sol.det.expected=(vid,fid)
                        assert not sol.process_frame(frame.to_ndarray(format='rgb24'),{'frame_id':fid,'video_id':vid})
                        count+=1
                assert count==video['n_frames']
                preflush=[{'video_id':vid,**t.to_dict()} for t in sol.buffer]
                assert preflush==[row for fid in sorted(baseline[vid]) for row in baseline[vid][fid]],'A tracking changed'
                result=sol.finish_video(meta); assert not sol.finish_video(meta)
                tracks,features,_=captured['value']; parents,edges=link_tracklets(tracks,features,config)
                mapping={row['track_id']:tracks[parents[i]]['track_id'] for i,row in enumerate(tracks)}
                expected_rows=[dict(row,track_id=mapping[row['track_id']]) for row in preflush]
                actual=[{'video_id':vid,**t.to_dict()} for t in result]
                assert actual==expected_rows and len(actual)==len(preflush)
                assert all({k:v for k,v in before.items() if k!='track_id'}=={k:v for k,v in after.items() if k!='track_id'}
                           for before,after in zip(preflush,actual))
                for row in actual: target.write(json.dumps(row,ensure_ascii=False)+'\n')
                for edge in edges:
                    all_edges.append(dict(edge,video_id=vid,from_id=tracks[edge['from_index']]['track_id'],to_id=tracks[edge['to_index']]['track_id']))
                outputs+=len(result); check=dict(sol.last_link_debug,video_id=vid,frames=count,output_rows=len(result),
                    replay_and_RGB_sec=time.perf_counter()-start,source_boxes_exact=True,offline_link_mapping_exact=True)
                video_checks.append(check); print(json.dumps(check,ensure_ascii=False),flush=True)
                save(a.output/'progress.json',{'videos':len(video_checks),'frames':sol.det.calls,'at':datetime.datetime.now().astimezone().isoformat()})
            assert next(stream,None) is None and sol.det.calls==expected[2]
        save(a.output/'links_without_GT.json',all_edges)
        # GT becomes available only after the full candidate output has been written.
        valid=validate_predictions(predictions,[VideoMeta.from_entry(v) for v in manifest['videos']]); assert valid['n_errors']==valid['n_warnings']==0
        truth=m.group(m.rows(a.input/'gt.jsonl')); candidate=m.group(m.rows(predictions))
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear,identity); variants={}
        for label,rows in [('D1_A',baseline),('D1_L2',candidate)]:
            cr={}; ir={}
            for video in manifest['videos']:
                vid=video['video_id']; data=m.data_for(truth[vid],rows[vid],video['n_frames'])
                cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            variants[label]={'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),
                'videos':{vid:{'CLEAR':cr[vid],'Identity':ir[vid]} for vid in cr}}
        prior_metrics=read(a.reference/'metrics.json')
        assert all(variants['D1_A'][key]==prior_metrics[key] for key in ['CLEAR','Identity'])
        save(a.output/'comparison.json',{'variants':variants,'scope':a.scope+', standard TrackEval, not platform score'})
        assert all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        save(a.output/'verification.json',{'decoded_frames':sol.det.calls,'output_rows':outputs,'schema':valid,'videos':video_checks,
            'source_boxes_and_frames_preserved':True,'base_A_exact_on_every_frame':True,'offline_link_map_equals_runtime':True,
            'GT_used_at_inference':False,'holdout_used':False,'cache_replay_not_full_FPS':True,
            'elapsed_sec':time.perf_counter()-started,'prediction_sha256':sha(predictions)})
        print(json.dumps(m.plain({k:{'IDF1':v['Identity']['IDF1'],'MOTA':v['CLEAR']['MOTA'],'FN':v['CLEAR']['CLR_FN'],
            'FP':v['CLEAR']['CLR_FP'],'IDSW':v['CLEAR']['IDSW']} for k,v in variants.items()}),indent=2),flush=True)
        state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','reference','trackeval','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--scope',choices=['cal','dev'],required=True)
    main(p.parse_args())
