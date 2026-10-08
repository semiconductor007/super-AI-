"""CPU evidence for changed event selection; no parameter fitting or relabeling."""
import json,math,argparse
from pathlib import Path
from acquire import sha,dump,now
EXP=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def lines(p):return [dict(json.loads(s),_line=i+1) for i,s in enumerate(p.read_text().splitlines())]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--run',required=True);a=ap.parse_args()
    run=EXP/'runs'/a.run;comparison=read(run/'comparison.json');findings=read(EXP/'analysis'/('findings_'+a.run+'.json'))
    control=a.root/comparison['control_reference_directory'];candidate=run/'candidate'
    gt=lines(a.root/read(EXP/'protocol.json')['prepared_input']/'landings.jsonl');by_line={g['_line']:g for g in gt}
    pred={n:lines(base/'predictions.jsonl') for n,base in [('control',control),('candidate',candidate)]}
    videos=[];cases=[]
    for change in findings['changes']:
        vid=change['video_id'];old=control/'diagnostics'/(vid+'_track.jsonl');new=candidate/'diagnostics'/(vid+'_track.jsonl')
        videos.append(dict(video_id=vid,control_track_sha256=sha(old),candidate_track_sha256=sha(new),track_bytes_equal=old.read_bytes()==new.read_bytes()))
        old_rows=lines(old);new_rows=lines(new);assert len(old_rows)==len(new_rows)
        differences=[];visibility_changes=0;visibility_changed_frames=[]
        for c,n in zip(old_rows,new_rows):
            assert c['frame_id']==n['frame_id']
            visibility_changes+=c['visible']!=n['visible']
            if c['visible']!=n['visible']:visibility_changed_frames.append(c['frame_id'])
            if c['visible'] and n['visible']:differences.append(math.hypot(c['x']-n['x'],c['y']-n['y']))
        ordered=sorted(differences)
        videos[-1].update(frames=len(old_rows),visibility_disagreements=visibility_changes,
                          visibility_changed_frames=visibility_changed_frames,
                          position_delta_max_px=max(ordered,default=0),position_delta_mean_px=sum(ordered)/len(ordered) if ordered else 0,
                          position_delta_p95_px=ordered[min(len(ordered)-1,int(len(ordered)*.95))] if ordered else 0,
                          jointly_visible_frames=len(ordered),position_deltas_over1px=sum(d>1 for d in ordered))
        for kind in ['gained_gt_lines','lost_gt_lines']:
            for line in change[kind]:
                g=by_line[line];near={}
                for n in pred:
                    near[n]=[dict(prediction_line=p['_line'],frame_id=p['frame_id'],frame_offset=p['frame_id']-g['frame_id'],
                                  x=p['x'],y=p['y'],distance_px=math.hypot(p['x']-g['x'],p['y']-g['y']))
                             for p in pred[n] if p['video_id']==vid and abs(p['frame_id']-g['frame_id'])<=1]
                cases.append(dict(video_id=vid,kind=kind,gt_line=line,GT=g,nearby_predictions=near,
                                  lost_case_description=('Candidate has a timely prediction, but all are farther than50px' if kind=='lost_gt_lines' and near['candidate'] and min(p['distance_px'] for p in near['candidate'])>50 else
                                                         'Candidate has no prediction within1frame' if kind=='lost_gt_lines' and not near['candidate'] else
                                                         'Inspect one-to-one match assignments; proximity alone is not a causal explanation')))
    rows=comparison['results'];fp_context={n:dict(near=sum(v['unmatched_prediction_context']['near_supplied_positive_events'] for v in rows[n]['by_video']),
                                                away=sum(v['unmatched_prediction_context']['away_from_supplied_positive_events'] for v in rows[n]['by_video'])) for n in rows}
    report=dict(created_at=now(),source_comparison_sha256=sha(run/'comparison.json'),videos=videos,cases=cases,fp_context_counts=fp_context,
                gained_matches=sum(len(r['gained_gt_lines']) for r in findings['changes']),lost_matches=sum(len(r['lost_gt_lines']) for r in findings['changes']),
                scope='Observed selection differences only; no hyperparameter changes. Supplied label completeness unknown; away does not prove idle time.')
    dump(EXP/'analysis'/('selection_diagnosis_'+a.run+'.json'),report)
    print(json.dumps(dict(all_tracks_byte_equal=all(v['track_bytes_equal'] for v in videos),gained=report['gained_matches'],lost=report['lost_matches'],fp_context=fp_context,
                         lost_cases=[dict(video=v['video_id'],gt_line=v['gt_line'],description=v['lost_case_description']) for v in cases if v['kind']=='lost_gt_lines']),indent=2))
if __name__=='__main__':main()
