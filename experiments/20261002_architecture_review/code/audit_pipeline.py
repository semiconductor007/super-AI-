"""Read-only frozen-cache architecture audit. Oracle results are diagnostics only."""
import csv,hashlib,json,math,subprocess,sys,zipfile
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/storage'); EXP=ROOT/'experiments/20261002_architecture_review'
DATA=ROOT/'participant/pingpang/public_data'
CONTROL=ROOT/'experiments/20261002_sg_timefit/runs/full_control/outputs'
CURRENT=ROOT/'experiments/20261002_sg_timefit/runs/full_lazy/outputs/pingpang'
PRETRAINED=ROOT/'experiments/blurball_20260929/run_robust'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
sys.path.insert(0,str(ROOT/'experiments/blurball_20260929/code/scoring'))
from participant.bounce_events import BounceConfig,_remove_isolated,_segments,_slope
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
from score import score_events,load_events,matches,prf

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def dump(name,data):
    (EXP/'analysis'/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
def clean_event(p):return {k:p[k] for k in ('frame_id','x','y')}

def stages(raw,bounds,poses,size,wrist):
    cfg=BounceConfig(); a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence'],1] for p in raw],dtype=float)
    a=a[np.isfinite(a).all(1)&(a[:,3]>=cfg.min_confidence)]
    result={'selected_observations':[dict(frame_id=int(p[0]),x=float(p[1]),y=float(p[2])) for p in a]}
    a,removed=_remove_isolated(a,cfg)
    result['cleaned_observations']=[dict(frame_id=int(p[0]),x=float(p[1]),y=float(p[2])) for p in a]
    segments,filled=_segments(a,cfg)
    for stage in ('window_eligible','impulse_candidates','table_candidates','support_candidates'):result[stage]=[]
    reasons={p['frame_id']:dict(reason='not_visible') for p in raw}
    for p in result['selected_observations']:reasons[p['frame_id']]=dict(reason='window_or_gap_boundary')
    for fid in removed:reasons[fid]=dict(reason='isolated_outlier')
    for seg in segments:
        w=cfg.window
        for i in range(w,len(seg)-w):
            point=seg[i];fid=int(point[0]);before,after=seg[i-w:i+1],seg[i:i+w+1]
            if not point[5] or before[:-1,5].sum()==0 or after[1:,5].sum()==0:continue
            event=dict(frame_id=fid,x=float(point[1]),y=float(point[2]));result['window_eligible'].append(event.copy())
            incoming,outgoing=_slope(before),_slope(after);product=np.linalg.norm(incoming)*np.linalg.norm(outgoing)
            if product<=1e-8:reasons[fid]=dict(reason='zero_velocity_product');continue
            turn=float(np.degrees(np.arccos(np.clip(np.dot(incoming,outgoing)/product,-1,1))))
            impulse=float(incoming[1]-outgoing[1]);evidence=dict(turn=turn,impulse=impulse)
            if impulse<cfg.min_y_velocity_change or turn<cfg.min_turn_degrees:
                reasons[fid]=dict(reason='impulse_or_turn_gate',**evidence);continue
            confidence=float(np.clip(np.mean(np.r_[before[:,3],after[1:,3]]),0,1))
            event['score']=float(.45*confidence+.25*min(turn/60,1)+.30*min(impulse/(4*cfg.min_y_velocity_change),1))
            result['impulse_candidates'].append(event.copy())
            if bounds is not None and not(bounds[0]<=point[1]<=bounds[2] and bounds[1]<=point[2]<=bounds[3]):
                reasons[fid]=dict(reason='table_gate',**evidence);continue
            result['table_candidates'].append(event.copy());k=3
            if i>=k and i+k<len(seg):
                pre,post=seg[i-k:i],seg[i+1:i+k+1]
                if pre[:,5].sum()>=2 and post[:,5].sum()>=2:
                    vi,vo=_slope(pre),_slope(post);norm=np.linalg.norm(vi)*np.linalg.norm(vo)
                    angle=float(np.degrees(np.arccos(np.clip(np.dot(vi,vo)/norm,-1,1)))) if norm>1e-8 else 0.
                    evidence.update(support_turn=angle,support_impulse=float(vi[1]-vo[1]))
                    if vi[1]-vo[1]<cfg.min_y_velocity_change or angle<cfg.min_turn_degrees:
                        reasons[fid]=dict(reason='support_gate',**evidence);continue
            result['support_candidates'].append(event.copy());reasons[fid]=dict(reason='passed_support',**evidence)
    # This is the full-control cache: every support candidate has a pose entry.
    assert {p['frame_id'] for p in result['support_candidates']}<=set(poses)
    kept,pose_diag=wrist.filter_with_poses(result['support_candidates'],poses,size)
    result['wrist_candidates']=kept
    for ev in pose_diag['evidence']:
        if ev['rejected']:reasons[ev['frame_id']].update(reason='wrist_gate',wrist_ratio=ev['nearest_wrist_distance_over_forearm'])
    final=[];suppression={}
    for p in sorted(kept,key=lambda e:(-e['score'],e['frame_id'])):
        blockers=[e for e in final if abs(p['frame_id']-e['frame_id'])<cfg.min_gap]
        if blockers:
            suppression[p['frame_id']]=blockers[0]['frame_id'];reasons[p['frame_id']].update(reason='nms',blocked_by=blockers[0]['frame_id'])
        else:final.append(p);reasons[p['frame_id']].update(reason='accepted')
    result['final']=sorted(final,key=lambda e:e['frame_id'])
    # Reproduce production exactly, including ranking scores, without modifying it.
    actual,_=detect_events(np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw]),bounds,'independent_wrists',lambda c:wrist.filter_with_poses(c,poses,size))
    assert result['final']==actual
    return result,reasons,pose_diag

def main():
    EXP.mkdir(parents=True,exist_ok=True);(EXP/'analysis').mkdir(exist_ok=True)
    assert not (EXP/'analysis/stage_summary.json').exists(),'Do not overwrite a completed audit'
    manifest=read(DATA/'manifest.json')['videos'];byid={v['video_id']:v for v in manifest}
    gt=load_events(DATA/'gt_public.jsonl',byid,ground_truth=True)
    pred=load_events(CONTROL/'predictions.jsonl',byid);new=load_events(CURRENT/'predictions.jsonl',byid)
    wrist=WristFilter.__new__(WristFilter);wrist.config=read(ROOT/'participant/pingpang/participant/configs/table_contact_v2.json')['pose']
    rows=[];fn_cases=[];fp_cases=[];all_gt=[];stage_outputs={};source_hashes={};timing=[]
    for video in manifest:
        vid=video['video_id'];raw=lines(CONTROL/'diagnostics'/f'{vid}_track.jsonl');saved=read(CONTROL/'diagnostics'/f'{vid}_events.json');d=saved['diagnostics']
        poses={int(k):p for k,p in d['candidate_filter']['poses'].items()}
        s,reasons,pose_diag=stages(raw,d['table_bounds'],poses,(video['width'],video['height']),wrist)
        assert s['final']==saved['events'],vid
        assert {(p['frame_id']) for p in pred[vid]}=={p['frame_id'] for p in new[vid]},vid
        s['all_heatmap_candidates']=[dict(frame_id=p['frame_id'],x=c['x'],y=c['y']) for p in raw for c in p['candidates']]
        old=lines(PRETRAINED/'diagnostics'/f'{vid}_track.jsonl')
        s['pretrained_selected_observations']=[clean_event(p) for p in old if p['visible']]
        s['pretrained_all_heatmap_candidates']=[dict(frame_id=p['frame_id'],x=c['x'],y=c['y']) for p in old for c in p['candidates']]
        stage_outputs[vid]=s
        for name,events in s.items():
            scored=score_events(events,gt[vid]);rows.append(dict(video_id=vid,angle=video['angle'],stage=name,**{k:scored[k] for k in ('tp','fp','fn','predictions','ignored_predictions','valid_gt')}))
        score=score_events(pred[vid],gt[vid]);fn_lines=set(score['fn_gt_lines']);fp_lines=set(score['fp_prediction_lines'])
        ordered=['selected_observations','cleaned_observations','window_eligible','impulse_candidates','table_candidates','support_candidates','wrist_candidates','final']
        for g in gt[vid]:
            if not g['valid']:continue
            coverage={stage:[p['frame_id'] for p in s[stage] if matches(p,g)] for stage in s}
            neighbors=[]
            for p in raw[max(0,g['frame_id']-3):g['frame_id']+4]:
                detail=dict(frame_id=p['frame_id'],visible=p['visible'],x=p['x'],y=p['y'],confidence=p['confidence'],candidate_count=len(p['candidates']),stage_evidence=reasons[p['frame_id']])
                if p['visible']:detail['distance_to_gt']=math.hypot(p['x']-g['x'],p['y']-g['y'])
                neighbors.append(detail)
            item=dict(video_id=vid,angle=video['angle'],gt_line=g['_line'],frame_id=g['frame_id'],x=g['x'],y=g['y'],matched=g['_line'] not in fn_lines,coverage=coverage,neighbors=neighbors)
            all_gt.append(item)
            if g['_line'] in fn_lines:
                missing=next((stage for stage in ordered if not coverage[stage]),'assignment_conflict')
                item['first_unavailable_stage']=missing
                item['interpretation']='Cache opportunity/gate evidence only; physical cause requires visual review'
                fn_cases.append(item)
        for p in pred[vid]:
            if p['_line'] not in fp_lines:continue
            valid=[g for g in gt[vid] if g['valid']]
            closest=min(valid,key=lambda g:(abs(p['frame_id']-g['frame_id']),math.hypot(p['x']-g['x'],p['y']-g['y'])))
            dt=abs(p['frame_id']-closest['frame_id']);distance=math.hypot(p['x']-closest['x'],p['y']-closest['y'])
            category='unmatched_event_physical_cause_unreviewed'
            if dt<=1 and distance>50:category='near_gt_time_wrong_coordinate'
            elif 1<dt<=4 and distance<=50:category='near_gt_position_wrong_time'
            elif matches(p,closest):category='one_to_one_duplicate'
            fp_cases.append(dict(video_id=vid,angle=video['angle'],prediction_line=p['_line'],**clean_event(p),category=category,nearest_gt=dict(frame_id=closest['frame_id'],x=closest['x'],y=closest['y'],frame_error=dt,distance=distance),stage_evidence=reasons[p['frame_id']],pose_evidence=next((e for e in pose_diag['evidence'] if e['frame_id']==p['frame_id']),None)))
        for path in [CONTROL/'diagnostics'/f'{vid}_track.jsonl',CONTROL/'diagnostics'/f'{vid}_events.json',PRETRAINED/'diagnostics'/f'{vid}_track.jsonl']:
            source_hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        timing.append(dict(video_id=vid,table_reason=d['table']['reason'],table_bounds=d['table_bounds'],raw_visible=sum(p['visible'] for p in raw),max_candidates=max(len(p['candidates']) for p in raw),pose_cache_rgb_bytes=video['n_frames']*854*480*3))
    summary={}
    for stage in stage_outputs[manifest[0]['video_id']]:
        stage_rows=[r for r in rows if r['stage']==stage];angles=[]
        for angle in ('0度','45度','90度'):
            subset=[r for r in stage_rows if r['angle']==angle];tp=sum(r['tp'] for r in subset);fn=sum(r['fn'] for r in subset);fp=sum(r['fp'] for r in subset)
            angles.append(dict(angle=angle,**prf(tp,fp,fn),oracle_precision_one_f1=2*tp/(2*tp+fn)))
        summary[stage]=dict(predictions=sum(r['predictions'] for r in stage_rows),matchable_gt=sum(r['tp'] for r in stage_rows),missed_gt=sum(r['fn'] for r in stage_rows),per_angle=angles,
                            diagnostic_oracle_accuracy_out_of_75=sum(25*r['oracle_precision_one_f1'] for r in angles),actual_accuracy_if_emit_all=sum(25*r['f1'] for r in angles))
    dump('stage_summary.json',summary);dump('stage_per_video.json',rows);dump('fn_cases.json',fn_cases);dump('fp_cases.json',fp_cases);dump('all_gt_opportunities.json',all_gt);dump('timing_geometry.json',timing)
    dump('case_summary.json',dict(fn=Counter(p['first_unavailable_stage'] for p in fn_cases),fp=Counter(p['category'] for p in fp_cases),counts=dict(fn=len(fn_cases),fp=len(fp_cases))))
    assert len(fn_cases)==20 and len(fp_cases)==29
    source_paths=[DATA/'manifest.json',DATA/'gt_public.jsonl',CONTROL/'predictions.jsonl',CURRENT/'predictions.jsonl',ROOT/'participant/pingpang/participant/bounce_events.py',ROOT/'participant/pingpang/participant/blurball_runtime/inference.py',ROOT/'participant/pingpang/participant/table_contact_v2/events.py',ROOT/'participant/pingpang/participant/table_contact_v2/table.py',ROOT/'participant/pingpang/participant/table_contact_v2/wrists.py',Path(__file__)]
    source_hashes.update({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    dump('provenance.json',dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),base_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),source_hashes=source_hashes,all_15_production_replays_exact=True,all_15_current_event_frames_equal=True,gpu_inference_run=False,training_run=False,oracle_definition='Best possible GT-informed selection of existing candidate coordinates, no false positives, no NMS restriction. Diagnostic conditional ceiling on public development data, NOT achievable validation performance or algorithm architecture upper bound.'))
    original=[]
    with zipfile.ZipFile(ROOT/'participant.zip') as z:
        for info in z.infolist():
            if info.is_dir():continue
            name=info.filename
            if not info.flag_bits&0x800:
                try:name=name.encode('cp437').decode('utf-8')
                except UnicodeError:pass
            actual=ROOT/name;equal=actual.is_file() and hashlib.sha256(actual.read_bytes()).digest()==hashlib.sha256(z.read(info)).digest()
            original.append(dict(path=name,unchanged=equal));assert equal,name
    dump('official_integrity.json',dict(files=len(original),all_unchanged=True,details=original))
    print(json.dumps({k:dict(matchable_gt=v['matchable_gt'],predictions=v['predictions'],oracle_accuracy=v['diagnostic_oracle_accuracy_out_of_75']) for k,v in summary.items()},indent=2))
    print(json.dumps(read(EXP/'analysis/case_summary.json'),ensure_ascii=False))

if __name__=='__main__':main()
