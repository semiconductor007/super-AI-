"""One frozen LOFO temporal-table comparison; call only after GPU evidence retrieval."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

EXP=Path(__file__).resolve().parents[1]; ROOT=EXP.parents[1]
INDEX=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json'
PARENT=ROOT/'experiments/20261107_masked_gap_decision/runs/lofo_v001'
CONTROL=ROOT/'experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001/LOFO/MASKED'
HELPER=ROOT/'experiments/20261107_gap_coordinate_frontend/code/evaluate_frozen_pose_gap.py'
FROZEN=ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
import participant
participant.__path__.append(str(FROZEN/'participant'))
from participant.table_guard_temporal_v001.runtime import retain_local_events
from participant.table_guard_temporal_v001.spatial import Config


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--anchors',type=Path,default=EXP/'runs/anchors_v001/temporal_anchors.json')
    parser.add_argument('--output',type=Path,default=EXP/'runs/development_evaluation_v001')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();state=dict(completed=False,exit_code=1,scoring_runs=0,training_runs=0,
        model_forwards=0,protected33_used=False,started_utc=datetime.now(timezone.utc).isoformat())
    try:
        anchors=read(args.anchors); actual=read(args.predictions)
        assert actual['source_anchor_manifest_sha256']==sha(args.anchors), 'GPU evidence is not the prepared manifest'
        videos={v['clip_id']:v for v in read(INDEX)['clips']}
        allowed=set(read(ROOT/'experiments/20261102_research_foundation/data/development_videos.json')['video_ids'])
        assert set(videos)==allowed and len(allowed)==121
        base={v['video_id']:v['events'] for v in read(PARENT/'predictions_by_video.json')}
        by_anchor={v['video_id']:v for v in anchors['videos']}
        predicted={v['video_id']:v for v in actual['videos']}
        assert set(base)==set(by_anchor)==set(predicted)==allowed
        folds={f['fold_id']:f for f in anchors['fold_models']}
        grouped=[];receipts=[]
        for vid in sorted(allowed):
            av,pv,meta=by_anchor[vid],predicted[vid],videos[vid]
            assert pv['fold_id']==av['fold_id'] and vid in folds[av['fold_id']]['validation_video_ids']
            assert pv['model_sha256']==folds[av['fold_id']]['sha256']
            obs=pv['observations'];assert len(obs)==len(av['anchors'])
            for a,b in zip(av['anchors'],obs):
                assert all(a[k]==b[k] for k in ['frame_id','pts_seconds','segment_id','image_sha256'])
                assert b['pts_seconds']==meta['pts_seconds'][b['frame_id']]
            sampler=SimpleNamespace(segments=av['segments'],anchors=obs)
            events=[SimpleNamespace(**e) for e in base[vid]]
            kept,decision=retain_local_events(events,meta['pts_seconds'],sampler,
                meta['width'],meta['height'],Config())
            assert all(e in events for e in kept)
            grouped.append(dict(video_id=vid,events=[vars(e) for e in kept]))
            receipts.append(dict(video_id=vid,fold_id=av['fold_id'],**decision))
        save(args.output/'predictions_by_video.json',grouped)
        save(args.output/'prior_receipts.json',receipts)
        h=module('temporal_table_existing_metrics',HELPER)
        assert sha(h.TIMELINE)==h.TIMELINE_SHA and sha(h.SCORER)==h.SCORER_SHA
        inputs=[args.predictions,args.anchors,INDEX,PARENT/'predictions_by_video.json',
                PARENT/'strict.json',CONTROL/'strict.json',CONTROL/'predictions_by_video.json',
                h.TIMELINE,h.SCORER,HELPER,Path(__file__),EXP/'protocol_v001.json']
        seal=dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
            prediction_sha256=sha(args.output/'predictions_by_video.json'),
            input_sha256={str(p):sha(p) for p in inputs},timeline_parsed_before_seal=False,
            scoring_runs_planned=1)
        save(args.output/'prediction_seal.json',seal)
        scorer=module('temporal_table_timeline_scorer',h.SCORER)
        timeline=read(h.TIMELINE)
        flat=[dict(e,clip_id=v['video_id'],native_frame_id=e['frame_id']) for v in grouped for e in v['events']]
        state['scoring_runs']=1
        result=scorer.evaluate(timeline,flat,0.0)
        assert result['eligible_positive_events']==680
        save(args.output/'strict.json',result)
        current=read(CONTROL/'strict.json');parent=read(PARENT/'strict.json')
        old_rows=read(CONTROL/'predictions_by_video.json')
        def keys(rows):return {(v['video_id'],e['frame_id'],e['pts_seconds'],e['x'],e['y']) for v in rows for e in v['events']}
        original=keys(old_rows);new=keys(grouped)
        report=dict(completed=True,scope='Development121 source-held-out temporal evaluation, not preciseXY or independent test',
            current=h.compact(current),parent_no_table=h.compact(parent),candidate=h.compact(result),
            versus_current=h.compare(result,current),versus_no_table=h.compare(result,parent),
            recovered_event_ids=sorted(h.hit_ids(result)-h.hit_ids(current)),lost_event_ids=sorted(h.hit_ids(current)-h.hit_ids(result)),
            added_output_count=len(new-original),removed_output_count=len(original-new),
            usable_events=sum(r['usable_events'] for r in receipts),
            neutral_reasons=dict(sum((Counter(r['neutral_reasons']) for r in receipts),Counter())),
            long_videos=[dict(video_id=r['video_id'],baseline_events=r['baseline_events'],selected_events=r['selected_events'],usable_events=r['usable_events'])
                for r in receipts if videos[r['video_id']]['pts_seconds'][-1]-videos[r['video_id']]['pts_seconds'][0]>10],
            scoring_runs=1,training_runs=0,model_forwards=0,protected33_used=False,
            input_seal_sha256=sha(args.output/'prediction_seal.json'))
        save(args.output/'report.json',report)
        save(EXP/'analysis/development_result_v001.json',report)
        state.update(completed=True,exit_code=0)
        print(json.dumps(report['candidate'],ensure_ascii=True))
    except Exception:
        state['error']=traceback.format_exc();raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start)
        save(args.output/'run_status.json',state);(args.output/'exit_code.txt').write_text(str(state['exit_code'])+'\n')


if __name__=='__main__':main()
