"""Same-input tracker comparison on the preassigned dev split, with grouped diagnostics."""
import argparse, hashlib, json, pathlib, subprocess, sys, time
import numpy as np
import standard_metrics as diag

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ['task-root','input','run','trackeval','output']:
        ap.add_argument('--'+name,required=True,type=pathlib.Path)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    trackeval_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.trackeval,text=True).strip()
    assert trackeval_commit=='12c8791b303e0a0b50f753af204249e622d0281a'
    sys.path.insert(0,str(a.task_root))
    from participant.tracker import IoUTracker
    from participant.bb_bytetrack_v1.solution import Solution
    from core.types import VideoMeta
    from validate import validate_predictions
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev'
    metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
    entries={v['video_id']:v for v in manifest['videos']}
    protocol=json.loads((a.run/'protocol.json').read_text(encoding='utf-8'))
    proc=json.loads((a.run/'process.json').read_text(encoding='utf-8'))
    assert proc['exit_code']==0
    frozen_check=json.loads((a.run/'verification.json').read_text(encoding='utf-8'))
    assert not frozen_check['files_changed_during_run'] and frozen_check['framework_integrity_exit']==0
    for f,h in protocol['hashes_before'].items():
        assert sha(pathlib.Path(f))==h,('Frozen asset changed',f)
    records=diag.rows(a.run/'detections.jsonl')
    expected=[(v['video_id'],f) for v in manifest['videos'] for f in range(v['n_frames'])]
    assert [(r['video_id'],r['frame_id']) for r in records]==expected
    assert len(records)==6750
    paths={'B0':a.output/'B0_replay_predictions.jsonl','C1_ByteTrack':a.output/'C1_replay_predictions.jsonl'}
    t=time.perf_counter(); current=None
    with paths['B0'].open('x',encoding='utf-8') as b,paths['C1_ByteTrack'].open('x',encoding='utf-8') as c:
        candidate=Solution(); candidate.config=protocol['config']
        class Detector:
            def detect(self,image):
                return self.detections.copy()
        candidate.det=Detector()
        for row in records:
            vid=row['video_id']; fid=row['frame_id']; meta=metas[vid]
            assert row['width']==meta.width and row['height']==meta.height
            if vid!=current:
                baseline=IoUTracker(); candidate.reset(meta); current=vid
                image=np.zeros((meta.height,meta.width,3),np.uint8)
            dets=np.asarray(row['detections'],dtype=row['dtype']).reshape(-1,5)
            assert len(dets)<=12 and np.isfinite(dets).all()
            assert not len(dets) or np.all(dets[:,4]>.35)
            for tid,box in baseline.update(dets.copy()):
                b.write(json.dumps({'video_id':vid,'frame_id':fid,'track_id':int(tid),
                    'bbox':[float(x) for x in box]},ensure_ascii=False)+'\n')
            candidate.det.detections=dets
            for track in candidate.process_frame(image,{'frame_id':fid}):
                c.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
    parity=paths['C1_ByteTrack'].read_bytes()==(a.run/'output/predictions.jsonl').read_bytes()
    validation={name:validate_predictions(path,list(metas.values())) for name,path in paths.items()}
    replay={'frames':len(records),'same_detection_inputs':True,
        'candidate_replay_byte_identical_to_official_full_run':parity,
        'baseline_full_run_this_phase':False,
        'baseline_replay_previously_verified_against_full_public_B0':True,
        'cache_only_replay_sec_not_full_inference_speed':time.perf_counter()-t,
        'schema_validation':validation,'hashes':{str(p):sha(p) for p in [*paths.values(),a.run/'detections.jsonl']}}
    (a.output/'replay_verification.json').write_text(json.dumps(replay,ensure_ascii=False,indent=2),encoding='utf-8')
    assert parity,'Candidate cache replay differs from full run'
    assert all(v['n_errors']==0 and v['n_warnings']==0 for v in validation.values())
    CLEAR,Identity=diag.setup(a.trackeval)
    clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
    diag.check_adapter(clear,identity)
    gt=diag.group(diag.rows(a.input/'gt.jsonl'))
    assert set(gt)==set(metas)
    assert sum(len(x) for frames in gt.values() for x in frames.values())==54674
    result={'protocol':'Fixed dev, TrackEval CLEAR/Identity IoU=.5, all frames; no ignore preprocessing; NOT official custom score',
        'same_detection_inputs_verified':True,'config':protocol['config'],'expected_frames':len(records),
        'holdout_inference':False,'training_runs':0,'parameter_searches':0,
        'trackeval_commit':trackeval_commit,'source_hashes':{
            str(p.resolve()):sha(p) for p in [pathlib.Path(__file__),pathlib.Path(__file__).parent/'standard_metrics.py',
                a.trackeval/'trackeval/metrics/clear.py',a.trackeval/'trackeval/metrics/identity.py']},'experiments':{}}
    for name,path in paths.items():
        pred=diag.group(diag.rows(path)); cr={}; ir={}; pervideo={}
        for vid,meta in metas.items():
            data=diag.data_for(gt[vid],pred[vid],meta.n_frames)
            cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            blanks=[f for f in range(meta.n_frames) if not gt[vid][f]]
            pervideo[vid]={'game':entries[vid]['game'],'cam':entries[vid]['cam'],'frames':meta.n_frames,
                'gt_tracks':data['num_gt_ids'],'predicted_tracks':data['num_tracker_ids'],
                'gt_boxes':data['num_gt_dets'],'predicted_boxes':data['num_tracker_dets'],
                'empty_gt_frames':len(blanks),'predictions_on_empty_gt_frames':sum(len(pred[vid][f]) for f in blanks),
                'empty_gt_frames_with_predictions':sum(bool(pred[vid][f]) for f in blanks),'CLEAR':cr[vid],'Identity':ir[vid]}
        def aggregate(vids):
            return {'video_count':len(vids),'frames':sum(metas[v].n_frames for v in vids),
                'empty_gt_frames':sum(pervideo[v]['empty_gt_frames'] for v in vids),
                'predictions_on_empty_gt_frames':sum(pervideo[v]['predictions_on_empty_gt_frames'] for v in vids),
                'CLEAR':clear.combine_sequences({v:cr[v] for v in vids}),
                'Identity':identity.combine_sequences({v:ir[v] for v in vids})}
        games={g:aggregate([v for v in metas if entries[v]['game']==g]) for g in sorted({v['game'] for v in entries.values()})}
        cams={c:aggregate([v for v in metas if entries[v]['cam']==c]) for c in ['main','switch']}
        result['experiments'][name]={'videos':pervideo,'games':games,'cameras':cams,'combined':aggregate(list(metas)),
            'macro_game_IDF1':sum(x['Identity']['IDF1'] for x in games.values())/len(games),
            'macro_game_MOTA':sum(x['CLEAR']['MOTA'] for x in games.values())/len(games)}
    result=diag.plain(result)
    (a.output/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v['combined'] for k,v in result['experiments'].items()},ensure_ascii=False,indent=2))
    print('Same-input parity and schema validation passed.',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()
