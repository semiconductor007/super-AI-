"""Training-ball diagnostics only: timing mapping and same-frame complementary coverage."""
import argparse,collections,datetime,hashlib,json,pathlib
import numpy as np


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def targets(video):
    data=read(pathlib.Path(video['annotation']));out={};ambiguous=0
    assert hashlib.sha256(pathlib.Path(video['annotation']).read_bytes()).hexdigest()==video['annotation_sha256']
    for f in data['frames']:
        boxes=[b for row in f['annotations'] if row['label']=='ball' for b in row.get('bbox_xyxy',[])]
        if len(boxes)!=1:
            ambiguous+=bool(boxes);continue
        b=np.array(boxes[0],np.float64);point=(b[:2]+b[2:])/2
        out[f['frame_id']]=point*np.array([512/data['frame_width'],288/data['frame_height']])
    return out,ambiguous


def metric(errors):
    finite=[e for e in errors if e is not None];hits=sum(e is not None and e<=3 for e in errors)
    return {'eligible_GT':len(errors),'predicted':len(finite),'within_3_grid_pixels':hits,
            'hit_fraction':hits/len(errors) if errors else None,'median_error_if_predicted_grid':float(np.median(finite)) if finite else None}


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);manifest=read(a.manifest);state=read(a.capture/'process.json')
    assert state['status']=='completed' and state['exit_code']==0 and state['videos_completed']==6
    mapping={};coverage={};overall=collections.defaultdict(list);fast_overall=collections.defaultdict(list);mapping_rows=[];per_frame=[]
    source_help=[]
    for video in manifest['videos']:
        vid=video['video_id'];truth,ambiguous=targets(video);points=np.load(a.capture/vid/'decoded_channels.npy');n=len(points)
        errors={};fast={}
        for ch in range(3):
            for offset in range(-4,2):
                key=f'ch{ch}/offset{offset}';values=[];rapid=[]
                for end in range(2,n):
                    f=end+offset
                    if f not in truth:continue
                    point=points[end,ch,:2];e=float(np.linalg.norm(point-truth[f])) if np.isfinite(point).all() else None
                    values.append(e)
                    if f-1 in truth and np.linalg.norm(truth[f]-truth[f-1])>3:rapid.append(e)
                errors[key]=metric(values);fast[key]=metric(rapid);overall[key].extend(values);fast_overall[key].extend(rapid)
        mapping[vid]={'all':errors,'rapid_motion_GT_over_3_grid_pixels_per_frame':fast,'ambiguous_ball_frames_excluded':ambiguous}
        outcomes=collections.Counter();channel_values=collections.defaultdict(list)
        for f in range(n-1):
            if f not in truth:continue
            # ch0 from end=f+2; ch1 from end=f+1; ch2 from end=f.
            baseline=points[f+1,1,:2];base_e=float(np.linalg.norm(baseline-truth[f])) if np.isfinite(baseline).all() else None
            row={'video_id':vid,'frame_id':f,'GT_center_grid':truth[f].tolist(),'baseline_error_grid':base_e,'channels':[]}
            other_hit=False
            for ch in range(3):
                end=f+2-ch
                if end<2 or end>=n:continue  # no vote from padded context, no duplicate tail frames
                point=points[end,ch,:2];e=float(np.linalg.norm(point-truth[f])) if np.isfinite(point).all() else None
                channel_values[str(ch)].append(e);other_hit|=ch!=1 and e is not None and e<=3
                row['channels'].append({'channel':ch,'input_end':end,'error_grid':e})
            baseline_hit=base_e is not None and base_e<=3
            outcomes['eligible']+=1;outcomes['baseline_hits']+=baseline_hit;outcomes['other_channel_hits']+=other_hit
            outcomes['ch1_wrong_or_missing_other_hit']+=not baseline_hit and other_hit
            outcomes['baseline_only_hit']+=baseline_hit and not other_hit
            per_frame.append(row)
        coverage[vid]={'counts':dict(outcomes),'channels_true_context_only':{k:metric(v) for k,v in channel_values.items()}}
        if outcomes['ch1_wrong_or_missing_other_hit']>0:source_help.append(video['group'])
    total={key:metric(values) for key,values in overall.items()};fast_total={key:metric(values) for key,values in fast_overall.items()}
    mapping_supported=True
    for ch in range(3):
        options={offset:fast_total[f'ch{ch}/offset{offset}']['hit_fraction'] for offset in range(-4,2)}
        valid={k:v for k,v in options.items() if v is not None}
        best=[offset for offset,v in valid.items() if v==max(valid.values())] if valid else []
        expected=ch-2;okay=expected in best and fast_total[f'ch{ch}/offset{expected}']['eligible_GT']>=10
        mapping_rows.append({'channel':ch,'expected_offset':expected,'rapid_motion_best_offsets':best,'supported':okay,
                             'all_frame_metrics':{str(o):total[f'ch{ch}/offset{o}'] for o in range(-4,2)},
                             'rapid_motion_metrics':{str(o):fast_total[f'ch{ch}/offset{o}'] for o in range(-4,2)}})
        mapping_supported&=okay
    counts={key:sum(v['counts'].get(key,0) for v in coverage.values()) for key in ['eligible','baseline_hits','other_channel_hits','ch1_wrong_or_missing_other_hit','baseline_only_hit']}
    result={'at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'mapping_supported':mapping_supported,
        'mapping':mapping_rows,'same_frame_counts':counts,'sources_with_complementary_hits':source_help,
        'complementarity_passes_predeclared_10_frames_3_sources':counts['ch1_wrong_or_missing_other_hit']>=10 and len(source_help)>=3,
        'candidate_selection_uses_GT':False,'oracle_union_is_diagnostic_only':True,'not_landing_or_event_score':True,
        'threshold':'Original .7, original centroid; hit radius3 at512x288 is a ball-observation diagnostic, not competition50px',
        'unannotated_frames_are_not_negatives':True,'public_used':False,'per_video_coverage':coverage}
    save(a.output/'mapping_and_coverage.json',result);save(a.output/'per_source_mapping.json',mapping)
    with (a.output/'frame_observations.jsonl').open('w',encoding='utf-8') as stream:
        for row in per_frame:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps({'mapping_supported':mapping_supported,'mapping_best':[r['rapid_motion_best_offsets'] for r in mapping_rows],
                      'counts':counts,'sources_with_help':source_help},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','capture','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
