"""Fixed descriptive diagnostics, not a deployable event selector."""
import hashlib, importlib.util, json, math, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

sys.dont_write_bytecode = True
W = Path(sys.argv[1]); E = Path(__file__).resolve().parents[1]
T = W/'experiments/z坐标相关处理汇总-张恒涛10.14'
O = W/'experiments/20261014_candidate_scope_cleanup'
R = W/'experiments/20261014_combo_conflict_selection/runs/full_v001'
OUT = E/'runs/saved_v001'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name, p):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s)
    sys.modules[name]=m; s.loader.exec_module(m); return m
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f: json.dump(x,f,ensure_ascii=False,indent=2); f.write('\n')
def clean(p): return {k:p[k] for k in ('frame_id','x','y')}
if OUT.exists(): raise RuntimeError('new run directory required')
protocol=read(E/'protocol.json')
lock=read(O/'versions/v001/source_manifest.json')
for rel,h in lock['sources'].items(): assert sha(O/'versions/v001'/rel)==h
for rel,h in read(R/'received_identity.json').items(): assert sha(R/rel)==h
S=module('frozen_z_audit_scorer',T/'reproduce/height/frozen_scorer.py')
P=module('frozen_z_audit_prior',O/'versions/v001/participant/pingpang/participant/e06_v001/prior.py')
L=module('frozen_z_audit_gap',O/'versions/v001/participant/pingpang/participant/e05_gap_v001/release.py')
manifest=read(T/'reproduce/height/manifest.json')['videos']; byid={v['video_id']:v for v in manifest}
zfile=T/'reproduce/predictions/endpoint_baseline_join_guided_endpoint.jsonl'
z=S.load_events(zfile,byid)
life={v['video_id']:v for v in read(O/'analysis/lifecycle_check.json')['videos']}
arms={a:{} for a in protocol['arms']}; diag={}; detector_comparison=[]
def append_gap(a,b):
    out=[clean(p) for p in a]
    for p in sorted(b,key=lambda x:x['frame_id']):
        if all(abs(p['frame_id']-q['frame_id'])>=10 for q in out): out.append(clean(p))
    return sorted(out,key=lambda x:x['frame_id'])
for meta in manifest:
    vid=meta['video_id']; d=read(R/'Release_v001/diagnostics'/f'{vid}_events.json')
    observations=[]; own_by_frame={}
    for row in d['raw_detections']:
        if row['center_is_padding']: continue
        f=row['observed_frame_id']; det=row['detection']
        p=dict(frame_id=f,timestamp_sec=f/meta['fps'],visible=det is not None and det['conf']>=.75)
        if p['visible']: p.update(x=det['x'],y=det['y'],confidence=det['conf']); own_by_frame[f]=p
        observations.append(p)
    ours, decisions=L.release(d['combo_final_original'],d['e03']['candidates'],observations,lambda p:bool(P.select([p],d['e06']['prior'],P.Config())[0]))
    assert decisions['additions']==life[vid]['additions']
    arms['ours'][vid]=[clean(p) for p in ours]; arms['z'][vid]=[clean(p) for p in z[vid]]
    arms['z_then_ours_gap10'][vid]=append_gap(z[vid],ours)
    arms['ours_then_z_gap10'][vid]=append_gap(ours,z[vid])
    keep,dec=P.select([clean(p) for p in z[vid]],d['e06']['prior'],P.Config())
    arms['z_with_existing_e06'][vid]=keep
    diag[vid]={'e06_removed':[r['event'] for r in dec['decisions'] if not r['kept']], 'gap_additions':decisions['additions']}
    # Raw z baseline uses source detector coordinates; compare only available emitted frames.
    raw_z=[json.loads(s) for s in (T/'reproduce/height/predictions/baseline.jsonl').read_text().splitlines() if s.strip()]
    for p in raw_z:
        if p['video_id']!=vid: continue
        q=own_by_frame.get(p['frame_id'])
        detector_comparison.append(dict(video_id=vid,frame_id=p['frame_id'],own_visible=q is not None,
           distance_px=math.hypot(p['x']-q['x'],p['y']-q['y']) if q else None))
# Save all generated streams BEFORE loading GT; scoring never affects generation.
for arm,vs in arms.items():
    path=OUT/arm/'predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=False)
    with path.open('x',encoding='utf-8') as f:
        for vid in byid:
            for p in vs[vid]:f.write(json.dumps(dict(video_id=vid,**p))+'\n')
gt=S.load_events(T/'reproduce/height/gt_public.jsonl',byid,ground_truth=True)
scores={}; matches={}
for arm in arms:
    preds=S.load_events(OUT/arm/'predictions.jsonl',byid); pervideo=[]; hit=set()
    for meta in manifest:
        vid=meta['video_id']; r=S.score_events(preds[vid],gt[vid]); pervideo.append(dict(video_id=vid,angle=meta['angle'],**r))
        hit.update((vid,x['gt_line']) for x in r['matches'])
    perangle=[]
    for angle in S.ANGLES:
        vs=[v for v in pervideo if v['angle']==angle]
        c={k:sum(v[k] for v in vs) for k in ('tp','fp','fn')}
        perangle.append(dict(angle=angle,**S.prf(**c),accuracy_points=25*S.prf(**c)['f1']))
    c={k:sum(v[k] for v in pervideo) for k in ('tp','fp','fn')}
    scores[arm]=dict(**S.prf(**c),accuracy_out_of_75=sum(a['accuracy_points'] for a in perangle),per_angle=perangle,
        ignored_predictions=sum(v['ignored_predictions'] for v in pervideo),per_video=pervideo)
    matches[arm]=hit
assert (scores['ours']['tp'],scores['ours']['fp'],scores['ours']['fn'])==(69,38,23)
assert (scores['z']['tp'],scores['z']['fp'],scores['z']['fn'])==(59,7,33)
assert abs(scores['ours']['accuracy_out_of_75']-51.37626262626263)<1e-9
assert abs(scores['z']['accuracy_out_of_75']-55.04694270928032)<1e-7
gmap={(vid,p['_line']):p for vid,ps in gt.items() for p in ps}
def events(keys):return [gmap[k] for k in sorted(keys)]
overlap=dict(shared=events(matches['ours']&matches['z']),ours_only=events(matches['ours']-matches['z']),
    z_only=events(matches['z']-matches['ours']),neither=events({k for k,p in gmap.items() if p['valid']}-matches['ours']-matches['z']))
for arm in scores:
    scores[arm]['vs_z']=dict(new_hit=events(matches[arm]-matches['z']),lost_hit=events(matches['z']-matches[arm]))
result=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol_sha256=sha(E/'protocol.json'),
    script_sha256=sha(Path(__file__)),scores=scores,overlap=overlap,diagnostics=diag,detector_sample_comparison=detector_comparison,
    inputs={str(p.relative_to(W)):sha(p) for p in [zfile,T/'reproduce/height/manifest.json',T/'reproduce/height/gt_public.jsonl',T/'reproduce/height/frozen_scorer.py',O/'analysis/lifecycle_check.json',O/'versions/v001/source_manifest.json',R/'received_identity.json']},
    limits=protocol['limits'],training_runs=0,model_forward_runs=0,full_inference_runs=0,FPS=None)
save(E/'analysis/saved_diagnostic.json',result)
print(json.dumps(dict(scores={k:{kk:v[kk] for kk in ['tp','fp','fn','accuracy_out_of_75']} for k,v in scores.items()},overlap={k:len(v) for k,v in overlap.items()},detector_points=len(detector_comparison)),ensure_ascii=False))
