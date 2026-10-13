"""Read-only count sensitivity audit; no model, matching or prediction changes."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def points(rows):
    return sum(25 * 2*r['tp'] / (2*r['tp']+r['fp']+r['fn']) for r in rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    args = ap.parse_args()
    if Path(args.run_id).name != args.run_id:
        raise ValueError('run-id must be a directory name')
    out = EXP/'runs'/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone(timedelta(hours=8))).isoformat()
    rels = {
        'b0': 'experiments/20261013_e06_official_trial/runs/full_v003/B0/public_score.json',
        'v001': 'experiments/20261013_e06_official_trial/runs/full_v003/E06_v001/public_score.json',
        'reference': 'experiments/20261013_e06_geometry_opportunity/runs/geometry_observations_v1/summary.json',
        'ledger': 'experiments/20261013_e06_geometry_opportunity/runs/nominal_v1/ledger.json',
        'review': 'experiments/20261013_e06_geometry_opportunity/analysis/visual_review.json',
        'prototype': 'experiments/20261013_e06_v004_envelope/runs/geometry_v1/results.json',
        'prototype_source': 'experiments/20261013_e06_v004_envelope/versions/v004/participant/pingpang/participant/e06_v004/envelope.py',
        'prior_source': 'experiments/20261013_e06_official_trial/versions/v001/participant/pingpang/participant/e06_v001/prior.py',
        'counterexample_image': 'experiments/20261013_e06_v004_envelope/analysis/half_table_failure.png',
    }
    receipt = {k: dict(path=v, sha256=sha256((ROOT/v).read_bytes()).hexdigest()) for k,v in rels.items()}
    b0, old, ref = [load(ROOT/rels[k]) for k in ('b0','v001','reference')]
    for value in (b0, old):
        assert abs(points(value['per_angle'])-value['scores']['accuracy_out_of_75']) < 1e-9
    assert abs(points(ref['per_angle'])-ref['accuracy_out_of_75']) < 1e-9
    ledger = load(ROOT/rels['ledger'])
    review = load(ROOT/rels['review'])
    assert len(review['rows']) == 93 and review['TP'] == 61 and review['FP'] == 32
    # The old ledger has a stale display field "visual_review": "pending".
    # Completion is established only by the separately timestamped review file.
    assert {(r['video_id'],r['frame_id']) for r in review['rows']} == {
        (r['video_id'],r['frame_id']) for r in ledger if r['score_kind'] in ('TP','FP')}
    base = points(old['per_angle'])
    ideal = points(ref['per_angle'])
    sensitivity = []
    for lost_total in range(1,5):
        scenarios = []
        for a in range(lost_total+1):
            for b in range(lost_total-a+1):
                losses = (a,b,lost_total-a-b)
                rows = [dict(r,tp=r['tp']-n,fn=r['fn']+n) for r,n in zip(ref['per_angle'],losses)]
                scenarios.append(dict(losses_by_angle=dict(zip([r['angle'] for r in rows],losses)),
                                      delta_from_v001=points(rows)-base))
        sensitivity.append(dict(lost_TP=lost_total,minimum_delta=min(r['delta_from_v001'] for r in scenarios),
                                maximum_delta=max(r['delta_from_v001'] for r in scenarios),scenarios=scenarios))
    per_angle = []
    for o,r in zip(old['per_angle'],ref['per_angle']):
        assert o['angle'] == r['angle'] and o['tp'] == r['tp'] and o['fn'] == r['fn']
        per_angle.append(dict(angle=o['angle'],old_fp=o['fp'],reference_fp=r['fp'],
                              conditional_gain=points([r])-points([o])))
    result = dict(
        qualification='Count perturbations of reused public-development aggregates, not an algorithm result, measured error rate, or independent validation. TP-loss cases assume no alternative matching recovers the removed match.',
        original_accuracy=points(b0['per_angle']),v001_accuracy=base,reference_accuracy=ideal,
        achieved_v001_delta=base-points(b0['per_angle']),conditional_reference_delta=ideal-base,
        per_angle=per_angle,
        fp_geometry=dict(Counter(r['geometry_class'] for r in ledger if r['score_kind']=='FP')),
        tp_geometry=dict(Counter(r['geometry_class'] for r in ledger if r['score_kind']=='TP')),
        count_sensitivity=sensitivity,
        scope_limits=dict(current_matched=61,current_unmatched_gt=31,
                          deletion_only_cannot_increase_maximum_matching_cardinality=True,
                          geometry_cannot_identify_interior_event_type=True),
        geometry_reliability_algebra=dict(max_penalty='.8 * r',keep_if='1 - penalty >= .5',
                                         deletion_requires_r_strictly_greater_than=.625,
                                         r_is='minimum pairwise box IoU, not whole-table confidence',
                                         ideal_stable_repeated_reference_r=1),
        training_runs=0,model_forwards=0,ssh_connections=0,full_inference_fps=None)
    for name,value in [('input_identity.json',receipt),('results.json',result)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    status = dict(status='ok',exit_code=0,started_at=started,
                  finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  purpose='audit arithmetic and static design',training_runs=0,model_forwards=0,ssh_connections=0)
    (out/'run_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8',newline='\n')
    (out/'exit_code.txt').write_text('0\n',encoding='utf-8',newline='\n')
    brief = {k:v for k,v in result.items() if k not in ('count_sensitivity','tp_geometry','fp_geometry','scope_limits','geometry_reliability_algebra')}
    brief['count_sensitivity'] = [{k:v for k,v in row.items() if k!='scenarios'} for row in sensitivity]
    output = json.dumps(brief,ensure_ascii=False,indent=2)
    (out/'run.log').write_text(output+'\n',encoding='utf-8',newline='\n')
    print(output)

if __name__ == '__main__':
    main()
