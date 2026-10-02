"""One planned structural ablation on unchanged previous full-run tracks."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/storage')
EXP=ROOT/'experiments/20261002_contact_geometry'
DATA=ROOT/'participant/pingpang/public_data'
OLD=ROOT/'experiments/20261002_table_roi/runs/full_roi/outputs'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
sys.path.insert(0,str(ROOT/'experiments/blurball_20260929/code/scoring'))
from participant.table_contact_v2.events import detect_events
from score import load_events,score_events,prf


def summarize(path,videos,gt):
    by_id={v['video_id']:v for v in videos};pred=load_events(path,by_id)
    rows=[dict(video_id=v['video_id'],angle=v['angle'],**score_events(pred[v['video_id']],gt[v['video_id']])) for v in videos]
    angles=[]
    for angle in ('0度','45度','90度'):
        group=[r for r in rows if r['angle']==angle]
        angles.append(dict(angle=angle,**prf(**{k:sum(r[k] for r in group) for k in ('tp','fp','fn')})))
    return dict(scope='Accuracy only: same saved tracks, no FPS',per_angle=angles,per_video=rows,
                accuracy_out_of_75=sum(25*r['f1'] for r in angles),
                totals={k:sum(r[k] for r in rows) for k in ('tp','fp','fn')})


def main():
    output=EXP/'runs/cached_independent';output.mkdir(parents=True,exist_ok=False)
    videos=json.loads((DATA/'manifest.json').read_text())['videos']
    gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    records={mode:[] for mode in ('baseline','independent_sides')};diagnostics=[]
    for video in videos:
        vid=video['video_id']
        raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        previous=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text())
        bounds=previous['diagnostics']['table_bounds']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        row=dict(video_id=vid)
        for mode in records:
            events,d=detect_events(a,bounds,mode)
            if mode=='baseline':assert events==previous['events'],vid
            records[mode].extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
            row[mode]=d
        diagnostics.append(row)
    results={}
    for mode,events in records.items():
        path=output/f'{mode}_predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        results[mode]=summarize(path,videos,gt)
        (output/f'{mode}_score_accuracy_only.json').write_text(json.dumps(results[mode],ensure_ascii=False,indent=2))
    (output/'diagnostics_summary.json').write_text(json.dumps(diagnostics,indent=2))
    summary={mode:dict(accuracy=s['accuracy_out_of_75'],totals=s['totals'],per_angle=s['per_angle']) for mode,s in results.items()}
    (EXP/'analysis/cached_comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
