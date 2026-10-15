"""Verify identical detection inputs, replay both trackers, score with frozen TrackEval."""
import argparse, collections, hashlib, json, pathlib, sys, time
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ['task-root','public','run','baseline-pred','trackeval','output']:
        ap.add_argument('--'+name,required=True,type=pathlib.Path)
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(args.task_root))
    from participant.tracker import IoUTracker
    from participant.bb_bytetrack_v1.solution import Solution
    from core.types import VideoMeta
    from validate import validate_predictions
    manifest=json.loads((args.public/'manifest.json').read_text(encoding='utf-8'))
    records=[json.loads(s) for s in (args.run/'detections.jsonl').read_text(encoding='utf-8').splitlines()]
    expected=[(v['video_id'],f) for v in manifest['videos'] for f in range(v['n_frames'])]
    assert [(r['video_id'],r['frame_id']) for r in records]==expected
    metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
    config=json.loads((args.task_root/'participant/configs/bb_bytetrack_v1.json').read_text(encoding='utf-8'))
    baseline_path=args.output/'B0_replay_predictions.jsonl'; candidate_path=args.output/'C1_replay_predictions.jsonl'
    start=time.perf_counter(); current=None
    with baseline_path.open('x',encoding='utf-8') as b,candidate_path.open('x',encoding='utf-8') as c:
        candidate=Solution(); candidate.config=config
        class Detector:
            def detect(self,image): return self.detections.copy()
        candidate.det=Detector()
        for row in records:
            vid=row['video_id']; fid=row['frame_id']
            if vid!=current:
                baseline=IoUTracker(); candidate.reset(metas[vid]); current=vid
                image=np.zeros((metas[vid].height,metas[vid].width,3),np.uint8)
            dets=np.asarray(row['detections'],dtype=row['dtype']).reshape(-1,5)
            assert len(dets)<=12 and (not len(dets) or np.all(dets[:,4]>.35))
            for tid,box in baseline.update(dets.copy()):
                b.write(json.dumps({'video_id':vid,'frame_id':fid,'track_id':int(tid),'bbox':[float(x) for x in box]},ensure_ascii=False)+'\n')
            candidate.det.detections=dets
            for track in candidate.process_frame(image,{'frame_id':fid}):
                c.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
    replay_sec=time.perf_counter()-start
    full_candidate=args.run/'output/predictions.jsonl'
    same_baseline=baseline_path.read_bytes()==args.baseline_pred.read_bytes()
    same_candidate=candidate_path.read_bytes()==full_candidate.read_bytes()
    parity={'frames':len(records),'detector_cache_sha256':sha(args.run/'detections.jsonl'),
        'baseline_replay_byte_identical_to_prior_full_run':same_baseline,
        'candidate_replay_byte_identical_to_full_run':same_candidate,
        'cache_only_replay_sec_not_inference_speed':replay_sec,
        'baseline_prediction_sha256':sha(args.baseline_pred),'candidate_prediction_sha256':sha(full_candidate)}
    (args.output/'replay_verification.json').write_text(json.dumps(parity,indent=2),encoding='utf-8')
    assert same_baseline,'Detection/runtime drift: baseline replay differs; do not claim same inputs'
    assert same_candidate,'Tracker replay differs from full candidate'
    for p in [baseline_path,candidate_path]:
        report=validate_predictions(p,list(metas.values()))
        assert report['n_errors']==0
    import standard_metrics as diag
    CLEAR,Identity=diag.setup(args.trackeval)
    clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False})
    identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
    diag.check_adapter(clear,identity)
    gt=diag.group(diag.rows(args.public/'gt_public.jsonl'))
    result={'protocol':'Same frozen standard TrackEval CLEAR/Identity as B0; not official custom scoring; public development only',
        'same_detection_inputs_verified':True,'config':config,'experiments':{}}
    for name,p in [('B0',args.baseline_pred),('C1_ByteTrack',full_candidate)]:
        predictions=diag.group(diag.rows(p)); cr={}; ir={}; pervideo={}
        for vid,meta in metas.items():
            data=diag.data_for(gt[vid],predictions[vid],meta.n_frames)
            cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            blank=[f for f in range(meta.n_frames) if not gt[vid][f]]
            pervideo[vid]={'frames':meta.n_frames,'gt_tracks':data['num_gt_ids'],'predicted_tracks':data['num_tracker_ids'],
                'predicted_boxes':data['num_tracker_dets'],'empty_gt_frames':len(blank),
                'predictions_on_empty_gt_frames':sum(len(predictions[vid][f]) for f in blank),
                'empty_gt_frames_with_predictions':sum(bool(predictions[vid][f]) for f in blank),
                'CLEAR':cr[vid],'Identity':ir[vid]}
        result['experiments'][name]={'videos':pervideo,'combined':{'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir)}}
    result=diag.plain(result)
    (args.output/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(parity,indent=2))
    print(json.dumps({k:v['combined'] for k,v in result['experiments'].items()},indent=2))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()
