from pathlib import Path
import json,hashlib,csv,sys
import numpy as np
sys.path.insert(0,'/participant/pingpang')
sys.path.insert(0,'/mnt/storage/experiments/blurball_20260929/code/scoring')
from score import load_events,score_events,prf
from participant.bounce_events import detect_bounces
from event_impulse import detect_impulses
P=Path('/mnt/storage/experiments/20261002_event_diagnosis')
DATA=Path('/participant/pingpang/public_data')
OLD=Path('/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/run_robust')
videos=json.loads((DATA/'manifest.json').read_text())['videos']
by_id={v['video_id']:v for v in videos}
gt=load_events(DATA/'gt_public.jsonl',by_id,ground_truth=True)
pair=P/'analysis'/'paired_current_tracks'
pair.mkdir(exist_ok=True)
records=[];diffs=[]
full=P/'runs/full_impulse/outputs'
for v in videos:
    vid=v['video_id']
    raw=[json.loads(l) for l in (full/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
    old=[json.loads(l) for l in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
    a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
    events,_=detect_bounces(a)
    replay,_=detect_impulses(a)
    expected=json.loads((full/'diagnostics'/f'{vid}_events.json').read_text())['events']
    assert replay==expected,vid
    records.extend(dict(video_id=vid,**{k:e[k] for k in ['frame_id','x','y']}) for e in events)
    shifts=[float(np.hypot(p['x']-q['x'],p['y']-q['y'])) for p,q in zip(raw,old) if p['visible'] and q['visible']]
    diffs.append(dict(video_id=vid,visibility_changed=sum(p['visible']!=q['visible'] for p,q in zip(raw,old)),
                      mean_shift_px=float(np.mean(shifts)) if shifts else None,max_shift_px=max(shifts) if shifts else None))
pred=pair/'reference_postprocess_predictions.jsonl'
pred.write_text(''.join(json.dumps(p)+'\n' for p in records))
pp=load_events(pred,by_id)
rows=[dict(video_id=v['video_id'],angle=v['angle'],**score_events(pp[v['video_id']],gt[v['video_id']])) for v in videos]
angles=[]
for angle in ['0度','45度','90度']:
    r=[v for v in rows if v['angle']==angle]
    angles.append({'angle':angle,**prf(**{k:sum(v[k] for v in r) for k in ['tp','fp','fn']})})
paired=dict(scope='Accuracy only, robust postprocessor on exactly candidate tracks; no FPS',per_angle=angles,
             per_video=rows,accuracy_points=sum(25*v['f1'] for v in angles),candidate_exact_replay_verified=True,
             track_changes_from_historical=diffs)
(pair/'score_accuracy_only.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2))
comparison=[]
for name,path in [
 ('官方参考（9月28日历史）',P/'analysis/reference_baseline_score.json'),
 ('队友微调robust（9月29日历史）',OLD/'score.json'),
 ('队友微调robust（本轮对照）',P/'runs/trained_control/outputs/score.json'),
 ('速度突变候选（本轮完整推理）',full/'score.json')]:
    s=json.loads(path.read_text())
    comparison.append(dict(name=name,score_path=str(path),f1_0=s['per_angle'][0]['f1'],
        f1_45=s['per_angle'][1]['f1'],f1_90=s['per_angle'][2]['f1'],
        accuracy=s['scores']['accuracy_out_of_75'],fps=s['performance']['primary_fps'],
        total=s['scores']['total_out_of_100'],**s['aggregate_event_metrics']))
(P/'analysis/comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
with (P/'analysis/comparison.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,['name','f1_0','f1_45','f1_90','accuracy','fps','total','tp','fp','fn','score_path'],extrasaction='ignore')
    w.writeheader();w.writerows(comparison)
(P/'analysis/source_hashes.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'code').glob('*') if f.is_file()},indent=2))
print(json.dumps(dict(comparison=comparison,paired_accuracy=paired['accuracy_points']),ensure_ascii=False,indent=2))

