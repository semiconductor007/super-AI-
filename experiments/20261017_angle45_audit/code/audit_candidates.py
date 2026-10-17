"""Read-only V002 candidate evidence audit; no classifier training or threshold search."""
import argparse
import csv
import json
import math
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_p1 as h


def identity(p):
    return p['frame_id'], p['x'], p['y']


def features(event, d, meta, modules):
    f = event['frame_id']
    obs = h.observations(d, meta)
    points = modules['release'].valid_points(obs)
    j = next((i for i, p in enumerate(points) if p['frame_id'] == f), None)
    raw = points[j] if j is not None else None
    direct_z = identity(event) in {identity(p) for p in d['automatic_z']['events']}
    e03 = next((p for p in d['e03']['centers'] if p['frame_id'] == f), {})
    result = dict(frame_id=f, x=event['x'], y=event['y'],
                  confidence=raw['confidence'] if raw else None,
                  origin_B0=identity(event) in {identity(p) for p in d['baseline_events']},
                  origin_E03=any(identity(p) == identity(event) for p in d['e03']['candidates']),
                  direct_z=direct_z,
                  geometry_known=d['automatic_z'].get('reference_frame') is not None,
                  e06_usable=d['e06']['prior']['usable'],
                  score=e03.get('score'), raw_score=e03.get('raw_score'),
                  e03_extra_support=e03.get('extra_support'),
                  e03_attenuation=e03.get('attenuation'),
                  support_known=False, support_reason='event_not_real_observation',
                  confidence_mean=None, local_delta=None, outer_delta=None,
                  impulse_dot=None, impulse_cosine=None, same_detection_coordinate=False)
    if raw is None:
        return result
    result['same_detection_coordinate'] = (event['x'],event['y']) == (raw['x'],raw['y'])
    if j < 2 or j+2 >= len(points):
        result['support_reason'] = 'five_real_points_unavailable'
        return result
    seq = points[j-2:j+3]
    result['support_frame_ids'] = [p['frame_id'] for p in seq]
    result['support_max_gap_sec'] = max(b['timestamp_sec']-a['timestamp_sec'] for a,b in zip(seq,seq[1:]))
    result['support_side_span_sec'] = max(seq[2]['timestamp_sec']-seq[0]['timestamp_sec'],seq[4]['timestamp_sec']-seq[2]['timestamp_sec'])
    if result['support_side_span_sec'] > .16+1e-9:
        result['support_reason'] = 'support_span'
        return result
    v = [modules['release'].velocity(a,b) for a,b in zip(seq,seq[1:])]
    if any(x is None for x in v):
        result['support_reason'] = 'support_gap'
        return result
    local = [v[2][k]-v[1][k] for k in (0,1)]
    outer = [v[3][k]-v[0][k] for k in (0,1)]
    dot = sum(a*b for a,b in zip(local,outer))
    norms = math.hypot(*local)*math.hypot(*outer)
    result.update(support_known=True, support_reason='five_real_points', local_delta=local,
                  outer_delta=outer, impulse_dot=dot,
                  impulse_cosine=dot/norms if norms else None,
                  confidence_mean=sum(p['confidence'] for p in seq)/len(seq))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve()
    assert out.is_relative_to(h.EXP/'runs')
    out.mkdir(parents=True,exist_ok=False)
    h.write(out/'command.json',dict(argv=sys.argv,python=sys.executable,cwd=str(Path.cwd()),started_utc=datetime.now(timezone.utc).isoformat()))
    intake=h.EXP/'cache/p1_server_intake_20261017';archive=intake/'full_v001_results.tar.gz'
    assert h.sha(archive)=='6e80976c84e29fcd2ca82e89b4886726c67d057d012a46ca984479a71f806734'
    manifest=h.read(intake/'manifest.json')['videos'];mods,hashes=h.modules()
    gt=mods['scorer'].load_events(intake/'gt_public.jsonl',{v['video_id']:v for v in manifest},ground_truth=True)
    reviews=h.read(h.ROOT/'experiments/20261016_gap_error_audit/analysis/reviewed_events.json')
    rows=[];fallback=[];base={};diagnostics={}
    with tarfile.open(archive) as t:
        for meta in manifest:
            vid=meta['video_id'];d=json.load(t.extractfile('runs/full_v001/V2_A/diagnostics/'+vid+'_events.json'))
            diagnostics[vid]=d;base[vid],_=h.replay(d,meta,mods,check=True)
            s=mods['scorer'].score_events(base[vid],gt[vid])
            tp={p['prediction_line'] for p in s['matches']};fp=set(s['fp_prediction_lines'])
            for i,event in enumerate(base[vid],1):
                r=features(event,d,meta,mods)
                review=next((x for x in reviews if x['kind']=='FP' and x['event']['video_id']==vid and identity(x['event'])==identity(event)),None)
                rows.append(dict(video_id=vid,angle=meta['angle'],classification='TP' if i in tp else 'FP' if i in fp else 'ignored',
                                 historical_category=review['category'] if review else None,**r))
            if vid in ['v000047','v000057','v000066','v000075','v000094']:
                equal=d['automatic_z']['current_2d']==base[vid]
                assert equal and not d['automatic_z']['events'] and not d['automatic_z']['candidates']
                fallback.append(dict(video_id=vid,existing_2d_fallback_exact=True,final_count=len(base[vid]),z_events=0,z_candidates=0))
    h.write(out/'event_evidence.json',rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/'event_evidence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
    summary={}
    for label in ['TP','FP','ignored']:
        subset=[r for r in rows if r['classification']==label]
        def count(predicate):return sum(bool(predicate(r)) for r in subset)
        summary[label]=dict(total=len(subset),direct_z=count(lambda r:r['direct_z']),
            five_point_support=count(lambda r:r['support_known']),
            non_z_opposing_impulses=count(lambda r:not r['direct_z'] and r['support_known'] and r['impulse_dot']<=0),
            confidence_min=min(r['confidence'] for r in subset if r['confidence'] is not None),
            confidence_max=max(r['confidence'] for r in subset if r['confidence'] is not None))
    h.write(out/'summary.json',dict(status='ok',scope='N0/N1 offline audit; labels used only in analysis',
        summary=summary,existing_unknown_fallback=fallback,helpers_sha256=hashes,script_sha256=h.sha(__file__),
        archive_sha256=h.sha(archive),baseline=h.score(base,manifest,gt,mods['scorer'])['aggregate'],
        caution='opposing two-side impulses are a diagnostic, not proof of false detection; no threshold chosen or output changed'))
    print(json.dumps(summary,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
