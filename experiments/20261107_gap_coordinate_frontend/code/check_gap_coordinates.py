"""Fixed development121 OOF added-point coordinate consistency diagnosis.

No model fitting/forward, media reading, event rescoring, algorithm edits, or
protected-label decoding. Existing strict-time matches are retained verbatim.
Approximate annotation regions are not precise spatial ground truth.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
GAP=ROOT/'experiments/20261107_masked_gap_decision'
DENSE=ROOT/'experiments/20261105_coverage_aware_events'
RES=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001'
PATHS=dict(
    allowed=ROOT/'experiments/20261102_research_foundation/data/development_videos.json',
    labels=ROOT/'04_训练集事件标注_154段.json',
    timeline=RES/'training/timeline.json',videos=RES/'runtime/videos.json',
    before=DENSE/'runs/lofo_v001/evaluation/window_dense_union/strict.json',
    after=GAP/'runs/lofo_v001/strict.json',predictions=GAP/'runs/lofo_v001/predictions.json',
    report=GAP/'runs/lofo_v001/report.json',review=GAP/'analysis/outcome_review_v001.json',
    inventory=GAP/'runs/dataset_v001/index.jsonl',
    proposal=GAP/'versions/v001/participant/pingpang/participant/gap_contact_v001/proposal.py',
    prior_coordinate_audit=ROOT/'experiments/20261107_geometry_decision_rethink/analysis/coverage_coordinate_v001.json')

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')

def allowed_labels(path,allowed):
    """Use the previously audited ID-before-payload framing, never json.load154."""
    raw=path.read_bytes();rows={}
    idre=re.compile(rb'(?m)^      "video_id": "([^"\r\n]+)",?\r?$')
    for match in re.finditer(rb'(?ms)^    \{\r?\n.*?^    \},?\r?$',raw):
        ids=idre.findall(match.group())
        if not ids:continue
        assert len(ids)==1
        vid=ids[0].decode('ascii')
        if vid not in allowed:continue
        assert vid not in rows
        row=json.loads(match.group().strip().rstrip(b','))
        assert row['video_id']==vid
        rows[vid]=row
    assert set(rows)==allowed
    return rows

def finite_number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)

def summarize(rows):
    matched=[r for r in rows if r['frozen_matched_event_id'] is not None]
    positioned=[r for r in matched if r['coordinate_comparison']['estimate_available']]
    regions=[r for r in matched if r['coordinate_comparison']['visual_region_available']]
    def stats(values):
        values=sorted(values)
        return dict(count=len(values),minimum=min(values,default=None),maximum=max(values,default=None),
            mean=sum(values)/len(values) if values else None)
    return dict(outputs=len(rows),assessments=dict(Counter(r['frozen_assessment'] for r in rows)),
        frozen_time_matched_outputs=len(matched),with_estimate=len(positioned),with_visual_region=len(regions),
        inside_visual_region=sum(r['coordinate_comparison']['inside_visual_region'] for r in regions),
        within_50px_of_visual_region=sum(r['coordinate_comparison']['distance_to_visual_region_px']<=50. for r in regions),
        within_50px_of_estimated_point=sum(r['coordinate_comparison']['distance_to_estimated_point_px']<=50. for r in positioned),
        distance_to_estimated_point_px=stats([r['coordinate_comparison']['distance_to_estimated_point_px'] for r in positioned]),
        distance_to_visual_region_px=stats([r['coordinate_comparison']['distance_to_visual_region_px'] for r in regions]),
        visual_region_width_px=stats([r['coordinate_comparison']['visual_region_width_px'] for r in regions]),
        visual_region_height_px=stats([r['coordinate_comparison']['visual_region_height_px'] for r in regions]),
        absolute_tau_to_output_pts_ms=stats([abs(r['tau_to_output_pts_ms']) for r in rows]),
        proposed_focused_review_ids=[r['candidate_id'] for r in matched if r['focused_review_reasons']],
        focused_review_reasons=dict(Counter(reason for r in matched for reason in r['focused_review_reasons'])))

def execute(run):
    allowed=set(read(PATHS['allowed'])['video_ids']);assert len(allowed)==121
    clips={c['clip_id']:c for c in read(PATHS['timeline'])['clips']}
    videos={v['clip_id']:v for v in read(PATHS['videos'])['clips']}
    assert set(clips)==set(videos)==allowed
    labels=allowed_labels(PATHS['labels'],allowed)
    mapping=[]
    for vid in sorted(allowed):
        v=videos[vid];c=clips[vid];l=labels[vid]
        assert l['source_sha256']==v['media_sha256']==c['media_sha256']
        assert l['num_frames']==v['frame_count']==c['frame_count']
        assert (l['frame_width'],l['frame_height'])==(v['width'],v['height'])
        assert v['pts_seconds']==c['pts_seconds']
        mapping.append(dict(video_id=vid,media_sha256=v['media_sha256'],width=v['width'],height=v['height'],
            frame_count=v['frame_count'],source_label_dimensions_framecount_media_sha_match=True,timeline_pts_exact=True))
    before,after=read(PATHS['before']),read(PATHS['after'])
    assert all(r['clip_id'] in allowed for result in (before,after) for r in result['event_outcomes'])
    old={r['candidate_id']:r for r in before['event_outcomes']}
    outcomes={r['prediction_id']:r for r in after['event_outcomes']}
    added=[r for r in outcomes.values() if r['candidate_id'] not in old]
    assert len(old)==763 and len(added)==36
    assert Counter(r['assessment'] for r in added)=={'tp':14,'fp_in_evaluable_range':14,'unknown_excluded':8}
    old_hits={p['event_id'] for p in before['matching']['pairs']}
    new_hits={p['event_id'] for p in after['matching']['pairs']}
    recoveries=new_hits-old_hits
    assert len(recoveries)==13 and not old_hits-new_hits
    assert recoveries==set(read(PATHS['review'])['recoveries']['retained'])
    pairs={p['prediction_id']:p['event_id'] for p in after['matching']['pairs']}
    events={e['event_id']:dict(e,video_id=c['clip_id']) for c in clips.values() for e in c['events']}
    predictions={p['candidate_id']:p for p in read(PATHS['predictions'])}
    inventory=[json.loads(line) for line in PATHS['inventory'].read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    assert all(r['video_id'] in allowed for r in inventory)
    natural={r['candidate']['candidate_id']:r for r in inventory if r['origin']=='natural'}
    assert len(natural)==116
    details=[]
    for p in added:
        vid=p['clip_id'];v=videos[vid];f=p['native_frame_id'];xy=[p['x'],p['y']]
        original=predictions[p['candidate_id']];n=natural[p['candidate_id']]
        assert original['clip_id']==n['video_id']==vid and f==p['frame_id']==original['frame_id']
        assert p['pts_seconds']==v['pts_seconds'][f]==original['pts_seconds']
        assert xy==[original['x'],original['y']]==[n['candidate']['x'],n['candidate']['y']]
        assert all(finite_number(x) for x in xy) and 0<=xy[0]<v['width'] and 0<=xy[1]<v['height']
        eid=pairs.get(p['prediction_id']);comparison=None;annotation=None;review=[]
        if eid is not None:
            e=events[eid];assert e['video_id']==vid and e['frame_interval'][0]<=f<=e['frame_interval'][1]
            source=labels[vid][e['source_list']][e['source_list_index']]
            assert source['event_id']==e['source_event_id'] and source['frame_interval']==e['source_frame_interval']
            pos=source['position'];assert pos['coordinate_system']=='original_image_pixels'
            estimated=[pos.get('x_estimate'),pos.get('y_estimate')];box=pos.get('uncertainty_xyxy')
            estimate_ok=all(finite_number(x) for x in estimated)
            box_ok=isinstance(box,list) and len(box)==4 and all(finite_number(x) for x in box)
            if box_ok:
                assert 0<=box[0]<=box[2]<=v['width'] and 0<=box[1]<=box[3]<=v['height']
                dx=max(box[0]-xy[0],0.,xy[0]-box[2]);dy=max(box[1]-xy[1],0.,xy[1]-box[3])
                db=math.hypot(dx,dy)
            else:db=None
            de=math.dist(xy,estimated) if estimate_ok else None
            comparison=dict(estimate_available=estimate_ok,visual_region_available=box_ok,
                distance_to_estimated_point_px=de,distance_to_visual_region_px=db,
                inside_visual_region=db==0. if box_ok else None,
                visual_region_width_px=box[2]-box[0] if box_ok else None,
                visual_region_height_px=box[3]-box[1] if box_ok else None)
            if not estimate_ok:review.append('no_estimated_coordinate_reference')
            if not box_ok:review.append('no_visual_region_reference')
            if box_ok and db>0.:review.append('outside_original_approximate_visual_region')
            if estimate_ok and de>50.:review.append('over_50px_from_approximate_point')
            annotation=dict(source_event_id=source['event_id'],source_list=e['source_list'],source_list_index=e['source_list_index'],
                frame_interval=e['frame_interval'],pts_interval_seconds=e['pts_interval_seconds'],
                source_event_exact_frame_id=source.get('frame_id'),representative_frame_id=source.get('representative_frame_id'),
                needs_position_review=source.get('needs_position_review'),position=pos,
                evidence=source.get('evidence'),neighbor_ball_reference=source.get('neighbor_ball_reference'))
        details.append(dict(candidate_id=p['candidate_id'],video_id=vid,family=clips[vid]['camera_family'],
            prediction_id=p['prediction_id'],frozen_assessment=p['assessment'],frozen_matched_event_id=eid,
            new_gt_recovery=eid in recoveries if eid is not None else False,
            reassigned_existing_gt=eid in old_hits if eid is not None else False,
            native_frame=f,pts_seconds=p['pts_seconds'],tau_seconds=n['candidate']['tau_seconds'],
            tau_to_output_pts_ms=1000.*(n['candidate']['tau_seconds']-p['pts_seconds']),
            output_xy=xy,coordinate_source=n['candidate']['coordinate_source'],image_bounds_valid=True,
            fit_gap=n['gap'],fit_rmse_px=n['gap']['rmse_image_heights']*v['height'],
            original_annotation=annotation,coordinate_comparison=comparison,focused_review_reasons=review,
            spatial_reference_status='original_approximate_annotation_only' if eid else 'no_frozen_time_match_no_xy_reference_assigned'))
    assert sum(r['new_gt_recovery'] for r in details)==13
    report=dict(schema='gap_added_coordinate_consistency.v1',input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in PATHS.values()},
        script_sha256=sha(Path(__file__)),scope='Frozen MASKED_GAP source-held-out development121 output; all 36 additions; no new matching or F1.',
        policy=dict(approximate_point_radius_px=50.,region_expansion='Euclidean distance to original rectangle <=50px',
            region_rule='Original annotation rectangle, unchanged; not a calibrated confidence region.',
            focus_rule='Existing time match lacks coordinate reference, lies outside original visual rectangle, or differs from approximate point by >50px. These are review flags, not failure labels.',
            unmatched_rule='No nearest-GT assignment to the14 temporal FP or8 unknown outputs.'),
        native_mapping_checks=mapping,all36=summarize(details),
        matched14=summarize([r for r in details if r['frozen_matched_event_id'] is not None]),
        recovered13=summarize([r for r in details if r['new_gt_recovery']]),
        reassigned1=summarize([r for r in details if r['reassigned_existing_gt']]),details=details,
        limitations=['No precise independent XY acceptance: original positions are estimates with mixed visual/official-ball-box/interpolation support, all retain uncertainty.',
            'A time-only TP is not automatically an official time-plus-coordinate TP. Neither inside-region nor <=50px to an approximate point is official joint F1.',
            'The13 GT recoveries remain distinct from14 matched added outputs; one new output takes an existing GT match from an unchanged old output.',
            'Coordinates are evaluated at continuous fitted tau while emitted frame/PTS is the nearest real frame; their time offset is reported without changing outputs.',
            'FP/unknown outputs have no accepted unique spatial reference in this check. Absence of an XY error number does not validate them.',
            'This check reads no media and makes no new visual annotation or physical-error attribution. No synthetic masking is run.'])
    save(run/'report.json',report);save(EXP/'analysis/coordinate_check_v001.json',report)
    compact={k:report[k] for k in ('all36','matched14','recovered13','reassigned1')}
    (run/'console.log').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(compact,ensure_ascii=True))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='coordinate_check_v001');args=parser.parse_args()
    assert args.run_name.startswith('coordinate_check_') and '/' not in args.run_name and '\\' not in args.run_name
    run=EXP/'runs'/args.run_name;run.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();status=dict(started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,completed=False,exit_code=1,
        training_runs=0,model_forwards=0,media_reads=0,new_scoring=0,new_matching=0,protected_payloads_decoded=0,ssh_connections=0)
    try:execute(run);status.update(completed=True,exit_code=0)
    except BaseException:
        status['error']=traceback.format_exc();(run/'console.log').write_text(status['error'],encoding='utf-8');raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start)
        save(run/'run_status.json',status);(run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')

if __name__=='__main__':main()
