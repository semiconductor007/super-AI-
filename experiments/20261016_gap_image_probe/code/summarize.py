"""Join frozen probe outputs to existing score assignments after feasibility gate."""
import ast
import hashlib
import json
from pathlib import Path
from collections import Counter
from datetime import datetime
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    if p.exists():raise FileExistsError(p)
    p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def main():
    protocol=read(EXP/'protocol.json');events=read(EXP/'runs/probe_v001/events.json');timings=read(EXP/'runs/probe_v001/timings.json')
    initial=(EXP/'code/probe_frozen_v001.py').read_bytes();current=(EXP/'code/probe.py').read_bytes()
    assert hashlib.sha256(initial).hexdigest()==protocol['source_hashes']['probe.py']
    assert initial.replace(b"if ob is None or ob['conf']<.75 or not accepted(reg):",b"if f not in gray or ob is None or ob['conf']<.75 or not accepted(reg):")==current
    nframes={r['video_id']:r['frames'] for r in timings}
    patch_points=[(r['event']['video_id'],p['frame_id']) for r in events for p in r['evidence'].get('point_evidence',[])]
    assert all(0<=f<nframes[v] for v,f in patch_points)
    correction=dict(initial_source_sha256=sha(EXP/'code/probe_frozen_v001.py'),current_source_sha256=sha(EXP/'code/probe.py'),
                    change='One missing-source-frame guard returning unknown; no thresholds or calculations changed.',
                    real_point_calls=len(patch_points),all_actual_point_source_frames_existed=True,real_probe_semantics_unchanged=True)
    save(EXP/'analysis/invalid_input_correction.json',correction)
    # Existing score is used only now, to audit coverage of ALL prior true positives.
    score=read(BASE/'score.json');labels={}
    for v in score['per_video']:
        for match in v['matches']:labels[match['prediction_line']]='TP'
        for i in v['fp_prediction_lines']:labels[i]='FP'
        for i in v['ignored_prediction_lines']:labels[i]='ignored'
    predictions=[json.loads(s) for s in (BASE/'predictions.jsonl').read_text().splitlines()]
    assert len(labels)==len(events)==110
    reviewed=read(ROOT/'experiments/20261016_gap_error_audit/analysis/reviewed_events.json')
    visual={r['id']:r['category'] for r in reviewed}
    rows=[]
    for i,(r,p) in enumerate(zip(events,predictions),1):
        assert r['event']==p
        kind=labels[i];id=f"{kind}_{p['video_id']}_{p['frame_id']:03d}"
        rows.append(dict(id=id,kind=kind,event=p,previous_visual_category=visual.get(id),**r['evidence']))
    synth=read(EXP/'runs/synthetic_v002/result.json');assert synth['status']=='rejected_for_candidate_use'
    assert not any(r['proposal_reject'] for r in rows)
    bykind={kind:dict(events=sum(r['kind']==kind for r in rows),proposals=sum(r['kind']==kind and r['proposal_reject'] for r in rows),
                       reasons=dict(Counter(r['reason'] for r in rows if r['kind']==kind))) for kind in ['TP','FP','ignored']}
    # Probe output leaves all frozen predictions byte-for-byte unchanged. No new score run.
    (EXP/'runs/probe_v001/unchanged_predictions.jsonl').write_bytes((BASE/'predictions.jsonl').read_bytes())
    result=dict(status='stopped_not_adopted',finished_at=datetime.now().astimezone().isoformat(),
                reason='No real rejection proposals; one synthetic low-contrast real ball falsely rejected. Predetermined safety stop, no retuning.',
                public_development_only=True,by_kind=bykind,synthetic_cases=len(synth['checks']),synthetic_failures=synth['failures'],
                event_reasons=dict(Counter(r['reason'] for r in rows)),point_reasons=dict(Counter(p['reason'] for r in rows for p in r.get('point_evidence',[]))),
                changed_final_predictions=0,current_tp_lost=0,current_fp_removed=0,
                unchanged_predictions_sha256=sha(EXP/'runs/probe_v001/unchanged_predictions.jsonl'),
                CPU_decode_seconds=sum(r['decode_cpu_seconds'] for r in timings),CPU_probe_seconds=sum(r['probe_cpu_seconds'] for r in timings),
                full_inference_FPS=None,new_accuracy_score=None,training_runs=0,model_forwards=0,server_connections=0,production_candidate_created=False,
                retained_baseline='gap speed V002; 20261016_gap_v002_delivery archive untouched')
    save(EXP/'analysis/result.json',result);save(EXP/'analysis/event_coverage.json',rows)
    # Compact synthetic evidence image: equal-marking false point versus low-contrast real ball.
    from check_synthetic import scene
    panels=[]
    for title,kind in [('BACKGROUND FEATURE','static_feature_switch'),('REAL BALL (gray 201 on 200)','equal_marking_ball')]:
        e,raw,regs,gray,w,h=scene(kind);tiles=[]
        for f in [-1,0,1]:
            crop=gray[f][124:147,218:263];img=cv2.cvtColor(cv2.resize(crop,(450,230),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
            cv2.putText(img,f'{title} f={f}',(4,18),0,.4,(0,255,255),1);tiles.append(img)
        panels.append(np.concatenate(tiles,axis=1))
    cv2.imwrite(str(EXP/'runs/synthetic_v002/low_contrast_counterexample.png'),np.concatenate(panels,axis=0))
    paths=[EXP/'protocol.json']+list((EXP/'analysis').glob('*.json'))+list((EXP/'code').glob('*.py'))+list((EXP/'runs').rglob('*.json'))
    save(EXP/'analysis/evidence_receipt.json',dict(status='sealed',files={p.relative_to(EXP).as_posix():sha(p) for p in paths}))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
