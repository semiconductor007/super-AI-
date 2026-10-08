"""CPU diagnosis: available ball observations near GT, not event performance."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]


def lines(p):
    return [dict(json.loads(s),_line=i+1) for i,s in enumerate(p.read_text(encoding='utf-8').splitlines()) if s.strip()]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    ap.add_argument('--mirror',type=Path,required=True)
    a=ap.parse_args()
    plan=json.loads((EXP/'protocol_v2.json').read_text(encoding='utf-8'))
    source=ROOT/plan['scorer']
    if not source.exists():source=a.mirror/plan['scorer']
    spec=importlib.util.spec_from_file_location('coverage_scorer',source)
    scorer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    run=EXP/'runs'/a.run
    output={}
    for dataset,gt_name in [('external','landings.jsonl'),('public','gt_public.jsonl')]:
        data=ROOT/plan[dataset+'_input']
        gt=lines(data/gt_name)
        manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))['videos']
        arms={}
        for arm in ['trained_with_ours','official_with_ours']:
            videos=[]
            for meta in manifest:
                vid=meta['video_id'];track=lines(run/(arm+'_'+dataset)/'diagnostics'/(vid+'_track.jsonl'))
                assert [p['frame_id'] for p in track]==list(range(meta['n_frames']))
                known=[g for g in gt if g['video_id']==vid and g['valid']]
                # Frozen BounceConfig.min_confidence, after each detector's own
                # unchanged >0.7 heatmap decoding policy.
                observations=[p for p in track if p['visible'] and p['confidence']>=0.25]
                score=scorer.score_events(observations,known)
                nearest=[]
                for g in known:
                    distances=[math.hypot(p['x']-g['x'],p['y']-g['y']) for p in observations if abs(p['frame_id']-g['frame_id'])<=1]
                    if distances:nearest.append(min(distances))
                videos.append(dict(video_id=vid,frames=len(track),visible_frames=len(observations),known_gt=len(known),
                    gt_with_matchable_observation=score['tp'],missing_matchable_gt=score['fn'],
                    gt_with_any_temporal_observation=len(nearest),
                    median_oracle_nearest_distance_px=statistics.median(nearest) if nearest else None))
            total=sum(v['known_gt'] for v in videos);matched=sum(v['gt_with_matchable_observation'] for v in videos)
            arms[arm]=dict(by_video=videos,known_gt=total,gt_with_matchable_observation=matched,
                          coverage=matched/total,visible_frames=sum(v['visible_frames'] for v in videos))
        output[dataset]=arms
    doc=dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),datasets=output,
        diagnostic_only=True,official_score=False,observation_min_confidence=0.25,
        meaning='GT-assisted maximum matching to ALL visible ball observations within1frame and50px. Measures available observation coverage, not predicted contact F1.',
        limitations='No ball GT for all flight frames; cannot measure whole-video detector precision. Multiple-neighbor support, contact selection, coordinate output and NMS may still fail. Not an independent model upper bound.',
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination=EXP/'analysis'/('detector_coverage_'+a.run+'.json')
    if destination.exists():raise ValueError('Refuse overwrite analysis')
    destination.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({dataset:{arm:dict(coverage=x['coverage'],matched=x['gt_with_matchable_observation'],gt=x['known_gt'])
                              for arm,x in arms.items()} for dataset,arms in output.items()},ensure_ascii=False))
