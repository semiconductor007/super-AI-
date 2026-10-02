from pathlib import Path
import json,sys,hashlib
import numpy as np
from collections import defaultdict
sys.path.insert(0,'/participant/pingpang')
sys.path.insert(0,'/mnt/storage/experiments/blurball_20260929/code/scoring')
from score import load_events,score_events,prf
from event_impulse import detect_impulses
ROOT=Path('/mnt/storage/experiments/20261002_event_diagnosis')
RUN=Path('/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/run_robust')
DATA=Path('/participant/pingpang/public_data')
out=ROOT/'analysis'/'cached_impulse_retry1'
out.mkdir(exist_ok=False)
videos=json.loads((DATA/'manifest.json').read_text())['videos']
records=[]
for v in videos:
    vid=v['video_id']
    raw=[json.loads(l) for l in (RUN/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
    trajectory=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence'],int(p['visible'])] for p in raw])
    events,diag=detect_impulses(trajectory)
    (out/f'{vid}_events.json').write_text(json.dumps(dict(events=events,diagnostics=diag),ensure_ascii=False,indent=2))
    for e in events:
        records.append(dict(video_id=vid,**{k:e[k] for k in ['frame_id','x','y']}))
pred=out/'predictions.jsonl'
pred.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in records))
by_id={v['video_id']:v for v in videos}
gt=load_events(DATA/'gt_public.jsonl',by_id,ground_truth=True)
pp=load_events(pred,by_id)
rows=[dict(video_id=v['video_id'],angle=v['angle'],**score_events(pp[v['video_id']],gt[v['video_id']])) for v in videos]
angles=[]
for angle in ['0度','45度','90度']:
    r=[v for v in rows if v['angle']==angle]
    counts={k:sum(v[k] for v in r) for k in ['tp','fp','fn','predictions','ignored_predictions']}
    angles.append({'angle':angle,**counts,**prf(counts['tp'],counts['fp'],counts['fn'])})
baseline=json.loads((RUN/'score.json').read_text())
old_matched={(v['video_id'],m['gt_line']) for v in baseline['per_video'] for m in v['matches']}
new_matched={(v['video_id'],m['gt_line']) for v in rows for m in v['matches']}
report=dict(scope='Public cached-track accuracy-only ablation; no new inference FPS or official total score',
            source_tracks=str(RUN/'diagnostics'),per_angle=angles,per_video=rows,
            accuracy_points=sum(25*a['f1'] for a in angles),
            previous_accuracy_points=sum(a['accuracy_points'] for a in baseline['per_angle']),
            recovered_gt=sorted(new_matched-old_matched),lost_gt=sorted(old_matched-new_matched))
(out/'score_accuracy_only.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='per_video'},ensure_ascii=False,indent=2))

