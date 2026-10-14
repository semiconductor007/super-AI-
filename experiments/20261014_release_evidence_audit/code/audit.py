"""Read-only diagnostic of frozen Release v001; no training or parameter search."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def rows(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m)
    return m

def score(pred, gt, ignore=True):
    # Independent matching implementation, same declared local ignore assumption.
    valid = [g for g in gt if g.get('valid', True)]
    invalid = [g for g in gt if not g.get('valid', True)]
    def near(p, g):
        return abs(p['frame_id']-g['frame_id']) <= 1 and math.hypot(p['x']-g['x'], p['y']-g['y']) <= 50
    ignored = [ignore and any(near(p, g) for g in invalid) for p in pred]
    edges = [[j for j, g in enumerate(valid) if near(p, g)] for p in pred]
    matching = {}
    def augment(i, seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in matching or augment(matching[j], seen):
                matching[j] = i; return True
        return False
    # Non-ignore predictions first preserves preference among maximum matchings.
    for i in sorted(range(len(pred)), key=lambda i: ignored[i]): augment(i, set())
    matched = set(matching.values())
    ni = sum(ignored[i] for i in range(len(pred)) if i not in matched)
    return dict(tp=len(matching), fp=len(pred)-len(matching)-ni, fn=len(valid)-len(matching), ignored=ni)

def aggregate(per_video, manifest, exclude=()):
    out = {}
    for angle in sorted({m['angle'] for m in manifest}):
        ids = [m['video_id'] for m in manifest if m['angle'] == angle and m['video_id'] not in exclude]
        if not ids: raise ValueError('Angle emptied; cannot retain official-style weighting')
        c = {k: sum(per_video[v][k] for v in ids) for k in ('tp','fp','fn','ignored')}
        denom = 2*c['tp']+c['fp']+c['fn']
        c['f1'] = 2*c['tp']/denom if denom else 0.
        out[angle] = c
    return dict(per_angle=out, accuracy_out_of_75=sum(25*c['f1'] for c in out.values()),
                counts={k:sum(c[k] for c in out.values()) for k in ('tp','fp','fn','ignored')})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    started=datetime.now(timezone(timedelta(hours=8))).isoformat()
    exp=a.workspace/'experiments/20261014_combo_conflict_selection';run=exp/'runs/full_v001'
    version=exp/'versions/v001';inner=version/'participant/pingpang/participant'
    evidence=read(run/'received_identity.json');sources=read(version/'source_manifest.json')['sources']
    for rel,h in evidence.items(): assert sha(run/rel)==h,rel
    for rel,h in sources.items(): assert sha(version/rel)==h,rel
    public=version/'participant/pingpang/public_data'
    inp=read(exp/'server_input_manifest.json')['files']
    for name in ('manifest.json','gt_public.jsonl'):assert sha(public/name)==inp[name]
    manifest=read(public/'manifest.json')['videos'];gt=rows(public/'gt_public.jsonl')
    release=load('frozen_release_audit',inner/'e05_local_v001/release.py')
    prior=load('frozen_prior_audit',inner/'e06_v001/prior.py')
    cfg=prior.Config(**read(inner/'e06_v001/config.json'))
    frozen_source=(inner/'e05_local_v001/release.py').read_text(encoding='utf-8')
    needle="if all(t['passed'] for t in turns):"
    assert frozen_source.count(needle)==1
    functions={}
    for mode,cond in [('full','True'),('gap_only','not close'),('turn_only','bool(close)')]:
        namespace={}
        exec(compile(frozen_source.replace(needle, f"if all(t['passed'] for t in turns) and ({cond}):"),str(inner/'e05_local_v001/release.py')+'#audit_'+mode,'exec'),namespace)
        functions[mode]=namespace['release']
    scored={arm:{} for arm in ['combo',*functions]};strict={arm:{} for arm in scored}
    details=[];actual=rows(run/'Release_v001/predictions.jsonl');control=rows(run/'Combo_v001/predictions.jsonl')
    for m in manifest:
        vid=m['video_id'];d=read(run/'Release_v001/diagnostics'/f'{vid}_events.json')
        obs=[]
        for row in d['raw_detections']:
            if row['center_is_padding']:continue
            f=row['observed_frame_id'];det=row['detection']
            p=dict(frame_id=f,timestamp_sec=f/m['fps'],visible=det is not None and det['conf']>=.75)
            if p['visible']:p.update(x=det['x'],y=det['y'],confidence=det['conf'])
            obs.append(p)
        outputs={'combo':d['combo_final_original']};decisions={}
        for mode,func in functions.items():
            outputs[mode],decisions[mode]=func(outputs['combo'],d['e03']['candidates'],obs,lambda p: bool(prior.select([p],d['e06']['prior'],cfg)[0]))
        def bare(rr):return [{k:p[k] for k in ('frame_id','x','y')} for p in rr if p['video_id']==vid]
        assert outputs['full']==bare(actual),vid
        assert outputs['combo']==bare(control),vid
        assert decisions['full']==d['local_release'],vid
        vg=[g for g in gt if g['video_id']==vid]
        for arm,pred in outputs.items():
            scored[arm][vid]=score(pred,vg);strict[arm][vid]=score(pred,vg,False)
        details.append(dict(video_id=vid,angle=m['angle'],table_usable=d['e06']['prior']['usable'],
                            additions={k:v['additions'] for k,v in decisions.items()},
                            accepted_reasons={k:dict(Counter(x['reason'] for x in v['decisions'] if x['accepted'])) for k,v in decisions.items()},
                            per_arm_counts={k:scored[k][vid] for k in scored}))
    summary={arm:aggregate(p,manifest) for arm,p in scored.items()}
    for arm in summary:summary[arm]['delta_vs_combo']=summary[arm]['accuracy_out_of_75']-summary['combo']['accuracy_out_of_75']
    for arm,folder in [('combo','Combo_v001'),('full','Release_v001')]:
        saved=read(run/folder/'public_score.json')
        assert abs(summary[arm]['accuracy_out_of_75']-saved['scores']['accuracy_out_of_75'])<1e-12
        for v in saved['per_video']:
            assert all(scored[arm][v['video_id']][k]==v[k] for k in ('tp','fp','fn'))
    leave=[]
    for m in manifest:
        v=m['video_id'];b=aggregate(scored['combo'],manifest,[v]);n=aggregate(scored['full'],manifest,[v])
        leave.append(dict(excluded=v,delta=n['accuracy_out_of_75']-b['accuracy_out_of_75']))
    strict_summary={arm:aggregate(p,manifest) for arm,p in strict.items()}
    for arm in strict_summary:strict_summary[arm]['delta_vs_combo']=strict_summary[arm]['accuracy_out_of_75']-strict_summary['combo']['accuracy_out_of_75']
    tiny=1e-6
    pts=[dict(frame_id=f,timestamp_sec=f/25,x=x,y=0,confidence=.99) for f,x in zip(range(1,6),[0,tiny,2*tiny,tiny,0])]
    tiny_result=release.intervening_turn(0,8,pts)
    assert tiny_result['passed']
    result=dict(started_at=started,finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                purpose='post-hoc audit, not new selection/independent validation',sha256={'script':sha(Path(__file__)), 'manifest':sha(public/'manifest.json'),'gt':sha(public/'gt_public.jsonl'),'release':sha(inner/'e05_local_v001/release.py'),'raw_receipt':sha(run/'received_identity.json')},
                verified_raw_files=len(evidence),verified_frozen_sources=len(sources),independent_recount_exact=True,
                per_arm=summary,per_video=details,leave_one_video_out_diagnostic=leave,
                no_ignore_sensitivity=strict_summary,tiny_turn_counterexample=tiny_result,
                ablation_implementation='Original release source in memory; only acceptance branch disabled, additions re-run chronologically. Not filter-only subtraction; not a deployed version.',
                limits=['Public15 repeatedly used for design/selection; diagnostics are post-hoc','Leave-one-video-out is sensitivity, not cross-validation','No-ignore case is sensitivity, not an alternative official scorer','No source independence/p-value inferred'],training_runs=0,model_forward_runs=0,ssh_connections=0)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'per_arm':summary,'leave_one_video_out':leave,'raw':len(evidence),'sources':len(sources)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
