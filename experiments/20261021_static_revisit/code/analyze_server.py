"""Real full-run scores plus the filter's contribution on each exact own stream."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.static_revisit_v001.filter import apply_filter
spec=importlib.util.spec_from_file_location('frozen_scorer',EXP/'code/frozen_scorer.py')
fs=importlib.util.module_from_spec(spec);spec.loader.exec_module(fs)

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p):
    d={}
    for line in p.read_text(encoding='utf8').splitlines():
        if line.strip():
            q=json.loads(line);d.setdefault(q['video_id'],[]).append(q)
    return d
def positions(events):return [(p['frame_id'],p['x'],p['y']) for p in events]
def digest_value(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

pub=ROOT/'participant/pingpang/public_data'
videos=read(pub/'manifest.json')['videos'];gt=jsonl(pub/'gt_public.jsonl')
result=dict(scope='public development full runs, not hidden evaluation',runs=[],same_stream=[],input_pairs=[])
for batch in ('full_v001','full_v002_reverse'):
    folder=EXP/'runs'/batch
    state=read(folder/'comparison_status.json')
    assert state['status']=='complete',state
    by_arm={s['arm']:s for s in state['completed']}
    for arm in ('baseline','static_revisit'):
        run=folder/arm
        score=read(run/'score.json')
        status=read(run/'run_status.json')
        assert status['status']=='ok' and status['validation']['n_errors']==0
        assert status['totals']['frames']==2109 and len(status['videos'])==15
        r=dict(batch=batch,arm=arm,prediction_sha256=sha(run/'predictions.jsonl'),
               scores=score['scores'],counts={k:score['aggregate_event_metrics'][k] for k in ('tp','fp','fn')},
               performance=status['performance'],timing=status['timing'],
               uncontaminated=by_arm[arm]['timing_uncontaminated'])
        result['runs'].append(r)
    actual=jsonl(folder/'static_revisit/predictions.jsonl')
    parent_counts={};final_counts={};deleted=[];replay_equal=True;raw_equal=True;parent_equal=True
    for v in videos:
        vid=v['video_id']
        base=read(folder/f'baseline/diagnostics/{vid}_events.json')
        new=read(folder/f'static_revisit/diagnostics/{vid}_events.json')
        parent=new['ds_unified_v001']['final_output']
        fps=new['automatic_z'].get('actual_container_fps') or v['fps']
        filtered,report=apply_filter(parent,new['raw_detections'],width=v['width'],height=v['height'],fps=fps)
        assert positions(filtered)==positions(actual.get(vid,[])),(batch,vid,'replay mismatch')
        raw_equal &= digest_value(base['raw_detections'])==digest_value(new['raw_detections'])
        parent_equal &= positions(parent)==positions(base['ds_unified_v001']['final_output'])
        before,after=fs.score_events(parent,gt[vid]),fs.score_events(filtered,gt[vid])
        for dest,score in ((parent_counts,before),(final_counts,after)):
            q=dest.setdefault(v['angle'],[0,0,0])
            for i,k in enumerate(('tp','fp','fn')):q[i]+=score[k]
        labels={m['prediction_line']:'TP' for m in before['matches']}
        labels.update({i:'FP' for i in before['fp_prediction_lines']})
        labels.update({i:'ignored' for i in before['ignored_prediction_lines']})
        for row in report['deleted']:
            i=next(i for i,p in enumerate(parent,1) if positions([p])==positions([row['event']]))
            deleted.append(dict(video_id=vid,event=row['event'],prior_label=labels[i]))
    points=lambda c:sum(25*2*t/(2*t+f+n) for t,f,n in c.values())
    result['same_stream'].append(dict(batch=batch,filter_replay_equals_complete_output=True,
        parent_accuracy_points=points(parent_counts),filtered_accuracy_points=points(final_counts),
        parent_angle_tp_fp_fn=parent_counts,final_angle_tp_fp_fn=final_counts,deleted=deleted))
    result['input_pairs'].append(dict(batch=batch,raw_detections_equal=raw_equal,
                                    current_output_equals_prototype_parent=parent_equal))
stability={}
for arm in ('baseline','static_revisit'):
    rows=[r for r in result['runs'] if r['arm']==arm]
    stability[arm]=dict(predictions_identical=len({r['prediction_sha256'] for r in rows})==1,
       full_fps=[r['performance']['infer_fps'] for r in rows],
       median_full_fps=statistics.median(r['performance']['infer_fps'] for r in rows),
       totals=[r['scores']['total_out_of_100'] for r in rows])
result['stability']=stability
result['no_new_tp_deleted']=all(d['prior_label']!='TP' for s in result['same_stream'] for d in s['deleted'])
result['all_timings_uncontaminated']=all(r['uncontaminated'] for r in result['runs'])
result['complete_fps_at_least_50']=all(f>=50 for f in stability['static_revisit']['full_fps'])
out=EXP/'analysis/server_result.json'
out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
print(json.dumps(result,ensure_ascii=False,indent=2))
