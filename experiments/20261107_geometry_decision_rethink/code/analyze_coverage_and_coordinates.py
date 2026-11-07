"""Fixed K=15 cache diagnosis; no fitting, model forward, media or protected payloads.

All development payloads are checked against the 121-ID allowlist. Original
mixed label bytes are framed by ID and only allowed records are JSON decoded.
This script does not score pseudo-XY or perform trajectory interpolation.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = None
PARENT = ROOT / 'experiments/20261105_coverage_aware_events'
THREE = ROOT / 'experiments/20261106_streaming_3d_restore'
RES = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001'
PATHS = dict(allowed=ROOT/'experiments/20261102_research_foundation/data/development_videos.json',
    index=PARENT/'runs/dataset_v001/index.jsonl', scores=PARENT/'runs/lofo_v001/oof_probabilities.npy',
    diagnosis=PARENT/'analysis/coverage_diagnosis_v001.json',
    timeline=RES/'training/timeline.json', observations=RES/'runtime/observations.jsonl',
    before=PARENT/'runs/lofo_v001/evaluation/window_dense_union/strict.json',
    after=THREE/'runs/cached_fusion_v002/strict.json',
    differences=THREE/'runs/cached_fusion_v002/event_differences.json',
    nominations=THREE/'runs/cached_fusion_v002/3d_nominations.json',
    spatial_diagnostics=THREE/'runs/cached_fusion_v002/video_diagnostics.jsonl',
    branches=PARENT/'runs/combined_runtime_v001/predictions.jsonl',
    labels=ROOT/'04_训练集事件标注_154段.json',
    event_source=THREE/'versions/v001/participant/pingpang/participant/streaming_3d_v001/events.py',
    fusion_source=THREE/'versions/v001/participant/pingpang/participant/streaming_3d_v001/fusion.py')

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if replace else 'x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def allowed_labels(path, allowed):
    # Inspect framing and video_id before decoding any payload. Never JSON-load
    # the complete mixed 154-record source, or open a protected video/feature.
    raw = path.read_bytes()
    rows = {}
    idre = re.compile(rb'(?m)^      "video_id": "([^"\r\n]+)",?\r?$')
    for m in re.finditer(rb'(?ms)^    \{\r?\n.*?^    \},?\r?$', raw):
        ids = idre.findall(m.group())
        if not ids:
            continue
        assert len(ids) == 1
        vid = ids[0].decode('ascii')
        if vid not in allowed:
            continue
        assert vid not in rows
        rows[vid] = json.loads(m.group().strip().rstrip(b','))
        assert rows[vid]['video_id'] == vid
    assert set(rows) == allowed
    return rows

def main():
    global RUN
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='coverage_coordinate_v004')
    args = parser.parse_args()
    assert args.run_name.startswith('coverage_coordinate_') and '/' not in args.run_name and '\\' not in args.run_name
    RUN = EXP / 'runs' / args.run_name
    RUN.mkdir(parents=True, exist_ok=False)
    tick = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        exit_code=1, completed=False, training_runs=0, new_model_forward=0, media_reads=0,
        protected_payloads_decoded=0, ssh_connections=0, new_precision_f1_scoring=0)
    try:
        allowed = set(read(PATHS['allowed'])['video_ids'])
        assert len(allowed) == 121
        clips = {c['clip_id']:c for c in read(PATHS['timeline'])['clips']}
        assert set(clips) == allowed
        index = lines(PATHS['index'])
        scores = np.load(PATHS['scores'], allow_pickle=False)
        assert scores.shape == (len(index), 3) == (17028, 3)
        assert np.isfinite(scores).all()
        by_video, by_frame = defaultdict(list), {}
        for i, row in enumerate(index):
            assert row['video_id'] in allowed and row['row_index'] == i
            by_video[row['video_id']].append(row)
            by_frame[row['video_id'], row['native_frame']] = row
        before, after = read(PATHS['before']), read(PATHS['after'])
        assert all(r['clip_id'] in allowed for result in (before,after) for r in result['event_outcomes'])
        before_hits = {p['event_id'] for p in before['matching']['pairs']}
        after_hits = {p['event_id'] for p in after['matching']['pairs']}
        eligible = set(before['matching']['adjacency'])
        events = {e['event_id']:dict(e,video_id=c['clip_id'],family=c['camera_family'])
                  for c in clips.values() for e in c['events'] if e['event_id'] in eligible}
        recovered = set(read(PATHS['differences'])['recovered_event_ids'])
        assert recovered == after_hits-before_hits and len(recovered) == 18
        old28 = [r for r in read(PATHS['diagnosis'])['event_details'] if 'no_candidate28' in r['target_groups']]
        assert len(old28) == 28
        observations = defaultdict(dict)
        for row in lines(PATHS['observations']):
            assert row['video_id'] in allowed
            if not row['center_is_padding']:
                observations[row['video_id']][row['native_frame']] = row

        gaps = []
        for old in old28:
            vid, eid = old['video_id'], old['event_id']
            a,b = old['frame_interval']; lo,hi = old['pts_interval_seconds']
            reliable = sorted(r['native_frame'] for r in by_video[vid])
            inside = [f for f in reliable if a <= f <= b]
            left = [f for f in reliable if f < a][-8:]
            right = [f for f in reliable if f > b][:8]
            def context(fs):
                times = [clips[vid]['pts_seconds'][f] for f in fs]
                return dict(frames=fs,pts_seconds=times,count=len(fs),
                    span_seconds=times[-1]-times[0] if len(times)>1 else 0.,
                    max_adjacent_gap_seconds=max((y-x for x,y in zip(times,times[1:])),default=None),
                    consecutive_native_frames=all(y==x+1 for x,y in zip(fs,fs[1:])))
            raw_inside=[observations[vid].get(f,{}).get('detection') for f in range(a,b+1)]
            gaps.append(dict(event_id=eid,video_id=vid,family=old['family'],frame_interval=[a,b],
                pts_interval_seconds=[lo,hi],dense_candidate_frames=inside,
                matched_dense_union=eid in before_hits,matched_with_3d=eid in after_hits,
                original_mechanism=old['mechanism'],any_interval_detection=any(x is not None for x in raw_inside),
                left8=context(left),right8=context(right),
                nearest_left_distance_seconds=lo-clips[vid]['pts_seconds'][left[-1]] if left else None,
                nearest_right_distance_seconds=clips[vid]['pts_seconds'][right[0]]-hi if right else None,
                bracketing_gap_seconds=clips[vid]['pts_seconds'][right[0]]-clips[vid]['pts_seconds'][left[-1]] if left and right else None))

        labels=allowed_labels(PATHS['labels'],allowed)
        label_events=[e for r in labels.values() for e in r['events']]
        position_rows=[e['position'] for e in label_events if isinstance(e.get('position'),dict)]
        dimension_checks=[]
        for vid in sorted(allowed):
            raw=labels[vid]
            sizes={(r['width'],r['height']) for r in observations[vid].values()}
            good=(sizes=={(raw['frame_width'],raw['frame_height'])} and raw['num_frames']==clips[vid]['frame_count']
                  and raw['source_sha256']==clips[vid]['media_sha256'])
            dimension_checks.append(dict(video_id=vid,source_width=raw['frame_width'],source_height=raw['frame_height'],
                source_frames=raw['num_frames'],native_sizes=sorted(sizes),native_frames=clips[vid]['frame_count'],
                source_media_sha256=raw['source_sha256'],native_media_sha256=clips[vid]['media_sha256'],matches=good))
        assert all(r['matches'] for r in dimension_checks)
        label_schema=dict(allowed_videos=len(labels),events=len(label_events),
            event_keys=sorted({k for e in label_events for k in e}),
            position_records=len(position_rows),position_key_counts=dict(Counter(k for p in position_rows for k in p)),
            position_is_exact_counts=dict(Counter(str(p.get('is_exact')) for p in position_rows)),
            position_estimation_method_counts=dict(Counter(str(p.get('estimation_method')) for p in position_rows)),
            coordinate_system_counts=dict(Counter(str(p.get('coordinate_system')) for p in position_rows)),
            point_kind_counts=dict(Counter(str(p.get('point_kind')) for p in position_rows)),
            uncertainty_kind_counts=dict(Counter(str(p.get('uncertainty_kind')) for p in position_rows)),
            localization_confidence_counts=dict(Counter(str(p.get('localization_confidence')) for p in position_rows)),
            needs_position_review_counts=dict(Counter(str(e.get('needs_position_review')) for e in label_events)),
            positions_with_estimated_xy=sum(p.get('x_estimate') is not None and p.get('y_estimate') is not None for p in position_rows),
            positions_with_exact_xy_named_fields=sum(p.get('x') is not None and p.get('y') is not None for p in position_rows),
            positions_with_explicit_point_frame=sum(p.get('point_frame_id') is not None for p in position_rows),
            positions_with_uncertainty_rectangle=sum(isinstance(p.get('uncertainty_xyxy'),list) and len(p['uncertainty_xyxy'])==4 for p in position_rows),
            position_field_examples=position_rows[:2],
            exact_event_frame_records=sum(e.get('frame_id') is not None for e in label_events),
            exact_position_claims=sum(p.get('is_exact') is True for p in position_rows),
            timeline_event_fields=sorted({k for c in clips.values() for e in c['events'] for k in e}))
        pair_by_event={p['event_id']:p['prediction_id'] for p in after['matching']['pairs']}
        output_by_id={p['prediction_id']:p for p in after['event_outcomes']}
        coarse=[]
        for eid in sorted(recovered):
            e=events[eid];vid=e['video_id']
            original=labels[vid][e['source_list']][e['source_list_index']]
            assert original['event_id']==e['source_event_id'] and original['frame_interval']==e['source_frame_interval']
            p=original['position'];pred=output_by_id[pair_by_event[eid]]
            assert p['coordinate_system']=='original_image_pixels'
            box=p['uncertainty_xyxy'];assert len(box)==4 and box[0]<=box[2] and box[1]<=box[3]
            assert 0<=box[0]<=box[2]<=labels[vid]['frame_width'] and 0<=box[1]<=box[3]<=labels[vid]['frame_height']
            x,y=pred['x'],pred['y']
            dx=max(box[0]-x,0.,x-box[2]);dy=max(box[1]-y,0.,y-box[3])
            distance=(dx*dx+dy*dy)**.5
            coarse.append(dict(event_id=eid,video_id=vid,matched_native_frame=pred['native_frame_id'],
                prediction_xy=[x,y],original_source_event_id=original['event_id'],
                estimated_xy=[p['x_estimate'],p['y_estimate']],uncertainty_xyxy=box,
                uncertainty_kind=p['uncertainty_kind'],localization_confidence=p['localization_confidence'],
                point_frame_id=p['point_frame_id'],is_exact=p['is_exact'],
                point_inside_original_visual_region=distance==0.,distance_to_visual_region_px=distance,
                within_50px_euclidean_expansion_of_region=distance<=50.,
                distance_to_estimated_center_px=((x-p['x_estimate'])**2+(y-p['y_estimate'])**2)**.5))
        xy_verified=0
        for p in after['event_outcomes']:
            row=by_frame[p['clip_id'],p['native_frame_id']]
            assert p['pts_seconds']==row['native_pts_seconds']
            assert (p['x'],p['y'])==(row['center_observation']['x'],row['center_observation']['y'])
            xy_verified+=1
        nomin=read(PATHS['nominations']); nby=defaultdict(list)
        for row in nomin:
            assert row['video_id'] in allowed
            nby[row['video_id']].append(row)
            obs=by_frame[row['video_id'],row['frame_id']]['center_observation']
            assert (row['x'],row['y'])==(obs['x'],obs['y'])
        diag=lines(PATHS['spatial_diagnostics'])
        assert {r['video_id'] for r in diag}==allowed
        inferred={(r['video_id'],d['frame_id']) for r in diag for d in r['nomination']['diagnostics'] if 'z_bottom_m' in d}
        branches={r['video_id']:r for r in lines(PATHS['branches'])}
        assert set(branches)==allowed
        sys.path.insert(0,str(THREE/'versions/v001/participant/pingpang/participant'))
        from streaming_3d_v001 import fusion
        original_nominate=fusion.nominate_events
        modes={}; selected_by_mode={}
        for mode in ('raw_top15','nms80ms_top15'):
            selected={}; summaries=[]; simulated=[]
            for vid in sorted(allowed):
                ordered=sorted(by_video[vid],key=lambda r:(-float(scores[r['row_index'],0]),r['native_pts_seconds'],r['native_frame']))
                chosen=[]
                for row in ordered:
                    if mode=='nms80ms_top15' and any(abs(row['native_pts_seconds']-r['native_pts_seconds'])<.08-1e-9 for r in chosen):
                        continue
                    chosen.append(row)
                    if len(chosen)==15:break
                chosen_ids={r['native_frame'] for r in chosen};selected[vid]=chosen_ids
                kept=[p for p in nby[vid] if p['frame_id'] in chosen_ids]
                # Replay only the already frozen ordinal selection with filtered
                # cached nominations. No model/perception/scorer is invoked.
                fusion.nominate_events=lambda evidence,kept=kept:dict(events=kept,status='cache_shortlist_simulation',counts=dict(nominations=len(kept)))
                b=branches[vid]
                out=fusion.fuse_result(dict(events=b['union'],dense_events=b['dense'],window_events=b['window']),None,minimum_separation_seconds=.08)
                simulated.extend(dict(p,video_id=vid) for p in out['events'])
                times=sorted(r['native_pts_seconds'] for r in chosen)
                close=sum(y-x<.08-1e-9 for x,y in zip(times,times[1:]))
                summaries.append(dict(video_id=vid,family=clips[vid]['camera_family'],
                    duration_seconds=clips[vid]['pts_seconds'][-1],candidate_centers=len(ordered),selected_centers=len(chosen),
                    existing_inferred_windows=sum((vid,f) in inferred for f in chosen_ids),
                    kept_3d_nominations=len(kept),raw_selected_adjacent_pairs_below80ms=close,
                    selected_frames=sorted(chosen_ids),
                    eligible_table_events=sum(e['video_id']==vid for e in events.values())))
            fusion.nominate_events=original_nominate
            sim_by=defaultdict(list)
            for p in simulated:sim_by[p['video_id']].append(p)
            details=[]
            for eid in sorted(recovered):
                e=events[eid];vid=e['video_id'];a,b=e['frame_interval']
                kept_nom=[p['frame_id'] for p in nby[vid] if a<=p['frame_id']<=b and p['frame_id'] in selected[vid]]
                kept_final=[p['frame_id'] for p in sim_by[vid] if a<=p['frame_id']<=b]
                candidate_interval=[r for r in by_video[vid] if a<=r['native_frame']<=b]
                details.append(dict(event_id=eid,video_id=vid,family=e['family'],frame_interval=[a,b],
                    retained_nomination_frames=kept_nom,retained_frozen_fusion_frames=kept_final,
                    best_interval_table_probability=max((float(scores[r['row_index'],0]) for r in candidate_interval),default=None)))
            modes[mode]=dict(k=15,rank='descending OOF P(table_contact), tie earlier PTS/frame; no argmax gate',
                temporal_nms_seconds=.08 if mode.startswith('nms') else None,
                selected_centers=sum(r['selected_centers'] for r in summaries),
                selected_existing_inferred_windows=sum(r['existing_inferred_windows'] for r in summaries),
                retained_3d_nominations=sum(r['kept_3d_nominations'] for r in summaries),
                recovered18_retained_nomination_events=sum(bool(r['retained_nomination_frames']) for r in details),
                recovered18_retained_after_frozen_fusion=sum(bool(r['retained_frozen_fusion_frames']) for r in details),
                close_selected_pairs=sum(r['raw_selected_adjacent_pairs_below80ms'] for r in summaries),
                by_source={f:dict(recovered18=sum(r['family']==f for r in details),retained=sum(r['family']==f and bool(r['retained_frozen_fusion_frames']) for r in details)) for f in sorted({c['camera_family'] for c in clips.values()})},
                per_video=summaries,recovered18_details=details)
            selected_by_mode[mode]=selected
        nogap=[r for r in gaps if not r['dense_candidate_frames']]
        report=dict(schema='geometry_rethink.coverage_coordinate.v1',
            input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in PATHS.values()},
            script_sha256=sha(Path(__file__)),
            coverage=dict(original28=28,dense_has_candidate=sum(bool(r['dense_candidate_frames']) for r in gaps),
                dense_union_matched=sum(r['matched_dense_union'] for r in gaps),
                after_3d_matched=sum(r['matched_with_3d'] for r in gaps),
                residual_no_candidate=len(nogap),residual_no_candidate_with_any_detection=sum(r['any_interval_detection'] for r in nogap),
                candidate_present_but_unmatched_dense=sum(bool(r['dense_candidate_frames']) and not r['matched_dense_union'] for r in gaps),
                residual_with_5_each_side=sum(len(r['left8']['frames'])>=5 and len(r['right8']['frames'])>=5 for r in nogap),
                residual_with_8_each_side=sum(len(r['left8']['frames'])>=8 and len(r['right8']['frames'])>=8 for r in nogap),
                details=gaps),
            coordinates=dict(original121_label_schema=label_schema,
                source_coordinate_provenance='Original agent annotation positions in allowed 121 records of 04_训练集事件标注_154段.json. Methods include visual image estimates, local ball-box trajectory interpolation after visual contact identification, and nearby official ball-box references. All retain explicit uncertainty. These are existing annotated estimates with mixed localization support, not newly generated model pseudo-labels; method and numeric-field counts are reported separately.',
                native_dimension_framecount_verified_videos=len(dimension_checks),native_mapping_checks=dimension_checks,
                verified_final_outputs_exact_native_observation_xy=xy_verified,
                verified_3d_nominations_exact_native_observation_xy=len(nomin),
                lifting_changes_output_xy=False,
                recovered18_coarse_position_diagnostic=dict(events=len(coarse),
                    inside_original_visual_region=sum(r['point_inside_original_visual_region'] for r in coarse),
                    within_50px_euclidean_expansion=sum(r['within_50px_euclidean_expansion_of_region'] for r in coarse),
                    distance_to_estimated_center_min_px=min(r['distance_to_estimated_center_px'] for r in coarse),
                    distance_to_estimated_center_max_px=max(r['distance_to_estimated_center_px'] for r in coarse),
                    region_width_min_px=min(r['uncertainty_xyxy'][2]-r['uncertainty_xyxy'][0] for r in coarse),
                    region_width_max_px=max(r['uncertainty_xyxy'][2]-r['uncertainty_xyxy'][0] for r in coarse),
                    region_height_min_px=min(r['uncertainty_xyxy'][3]-r['uncertainty_xyxy'][1] for r in coarse),
                    region_height_max_px=max(r['uncertainty_xyxy'][3]-r['uncertainty_xyxy'][1] for r in coarse),
                    definition='Keep existing strict-time matching; compare its output XY to original approximate visual rectangle. Expansion means Euclidean distance to rectangle <=50px, not official distance to a precise GT center.',
                    limits='Human-estimated visual region is not a statistical confidence interval or exact contact-frame annotation. Counts are coarse positional consistency, never joint F1/official accuracy/independent validation.',details=coarse),
                verdict='Original agent visual estimates exist; all is_exact=false. They support qualified coarse positional consistency, not a true official 50px joint score. Existing 121 evaluation timeline remains temporal-only.'),
            fixed_top15=modes,
            primary_method_reference=dict(url='https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html',
                verified='OpenCV pinhole projection u=fx*Xc/Zc+cx, v=fy*Yc/Zc+cy.',
                inference='Substituting quadratic world motion into perspective projection yields ratios of polynomials; image-space quadratic fitting is only a local approximation, not an exact physical constraint.'),
            limitations=['This is two predeclared interpretations of user-fixed K=15, no search over K or thresholds.',
                'Exact candidate-center shortlisting retains cached windows unchanged; sharing geometry across nearby centers is a different unvalidated algorithm.',
                'A selected center needs surrounding observations, registration, and a valid reference; reducing centers does not multiply end-to-end FPS by the same factor.',
                'Existing inferred-window count differs from 17028 possible reliable centers. Source-held-out dense probabilities remain repeatedly used development evidence.',
                'Recorded neighboring points are detector-confidence observations, not visually confirmed physical ball tracks. Gaps do not certify extrapolation feasibility.',
                'Quadratic fitting must use real PTS; perspective projection of 3D ballistic motion is generally rational in time, not exactly quadratic in image coordinates.',
                'A contact changes velocity; fitting one smooth parabola across the contact or across occlusion/camera motion is not justified.',
                'No image inspection, new coordinates, new events, model inference, or trajectory fitting was performed.'])
        save(RUN/'report.json',report)
        save(EXP/'analysis/coverage_coordinate_v001.json',report,replace=True)
        compact=dict(coverage={k:v for k,v in report['coverage'].items() if k!='details'},
            coordinates={k:v for k,v in report['coordinates'].items() if k!='native_mapping_checks'},top15={m:{k:v for k,v in r.items() if k not in ('per_video','recovered18_details')} for m,r in modes.items()})
        message=json.dumps(compact,ensure_ascii=False,indent=2)
        (RUN/'console.log').write_text(message+'\n',encoding='utf-8')
        print(message)
        status.update(completed=True,exit_code=0)
    except BaseException:
        status['error']=traceback.format_exc()
        (RUN/'console.log').write_text(status['error'],encoding='utf-8')
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(RUN/'run_status.json',status)
        (RUN/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')

if __name__=='__main__':
    main()
