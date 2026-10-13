"""Disclosed supplementary fixed-formula observation-quality diagnosis."""
import json,hashlib,importlib.util,argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True);a=ap.parse_args()
    out=EXP/'runs/geometry_observations_v1';out.mkdir(exist_ok=False)
    started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    frozen=load(EXP/'analysis/regions_frozen.json');assert sha(EXP/'analysis/image_regions.json')==frozen['regions_sha256']
    regions=load(EXP/'analysis/image_regions.json');protocol=load(EXP/'protocol_geometry_observations.json')
    old=ROOT/'experiments/20261013_e06_official_trial';run=old/'runs/full_v003';pub=old/'versions/v001/participant/pingpang/public_data'
    spec=importlib.util.spec_from_file_location('prior',old/'versions/v001/participant/pingpang/participant/e06_v001/prior.py')
    import sys
    prior=importlib.util.module_from_spec(spec);sys.modules['prior']=prior;spec.loader.exec_module(prior)
    scorer=a.code_root/'experiments/blurball_20260929/code/scoring/score.py';assert sha(scorer)==load(old/'protocol.json')['data']['scorer_sha256']
    spec=importlib.util.spec_from_file_location('score',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    ms=load(pub/'manifest.json')['videos'];byid={m['video_id']:m for m in ms};gt=sc.load_events(pub/'gt_public.jsonl',byid,ground_truth=True)
    base=[json.loads(s) for s in (run/'B0/predictions.jsonl').read_text(encoding='utf8').splitlines()]
    ledger=load(EXP/'runs/nominal_v1/ledger.json');kept=[];diags={}
    for m in ms:
        vid=m['video_id'];ps=[np.array(p,np.float32)*3 for p in regions['videos'][vid]['polygons']]
        indices=protocol['sample_polygon_indices'].get(vid,[0,0,0]);obs=[]
        for idx in indices:
            p=ps[idx];obs.append(dict(box=[float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())],score=1.))
        ref=prior.build_prior(obs,m['width'],m['height'],m['fps'],m['n_frames'],prior.Config())
        hull=cv2.convexHull(np.concatenate(ps));band=20*m['height']/1080
        decisions=[]
        for p in base:
            if p['video_id']!=vid:continue
            sd=float(cv2.pointPolygonTest(hull,(p['x'],p['y']),True));distance=max(0.,-sd-band-20*m['height']/1080)
            penalty=.8*ref['reliability']*min(1.,distance/ref['distance_scale']) if ref['usable'] else 0.
            keep=1.-penalty>=.5
            if keep:kept.append(p)
            decisions.append(dict(**p,kept=keep,score=1.-penalty,signed_distance=sd))
        diags[vid]=dict(reference_prior=ref,decisions=decisions)
    scores=[dict(video_id=m['video_id'],angle=m['angle'],**sc.score_events([dict(p,_line=i) for i,p in enumerate(kept,1) if p['video_id']==m['video_id']],gt[m['video_id']])) for m in ms]
    perangle=[]
    for angle in sc.ANGLES:
        perangle.append(dict(angle=angle,**sc.prf(**{k:sum(r[k] for r in scores if r['angle']==angle) for k in ('tp','fp','fn')})))
    accuracy=sum(25*r['f1'] for r in perangle)
    lookup={(r['video_id'],r['frame_id']):r for v in diags.values() for r in v['decisions']}
    clear=[r for r in ledger if r['score_kind']=='FP' and r['geometry_class']=='certainly_outside' and not lookup[(r['video_id'],r['frame_id'])]['kept']]
    lost=[r for r in ledger if r['score_kind']=='TP' and not lookup[(r['video_id'],r['frame_id'])]['kept']]
    oldscore=load(run/'E06_v001/public_score.json')
    result=dict(qualification=protocol['interpretation'],aggregate={k:sum(r[k] for r in scores) for k in ('tp','fp','fn')},accuracy_out_of_75=accuracy,
        delta_from_v001=accuracy-oldscore['scores']['accuracy_out_of_75'],per_angle=perangle,per_video=scores,clear_additional_rejections=clear,matched_removed=lost,
        reintroduced_old_rejections=[p for p in kept if p not in [json.loads(s) for s in (run/'E06_v001/predictions.jsonl').read_text(encoding='utf8').splitlines()]],
        gate_pass=len(clear)>=3 and len({r['video_id'] for r in clear})>=2 and accuracy-oldscore['scores']['accuracy_out_of_75']>=.5 and not lost,
        protocol_sha256=sha(EXP/'protocol_geometry_observations.json'),region_sha256=sha(EXP/'analysis/image_regions.json'))
    dump(out/'summary.json',result);dump(out/'geometry_diagnostics.json',diags)
    with (out/'reference_predictions.jsonl').open('x',encoding='utf8') as f:
        for p in kept:f.write(json.dumps(p)+'\n')
    dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),model_forwards=0,training_runs=0,server_access=False,full_inference_fps=None))
    (out/'exit_code.txt').write_text('0\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_angle','per_video','clear_additional_rejections','matched_removed')},ensure_ascii=False))
    print('Clear additional outside FP:',[(r['video_id'],r['frame_id']) for r in clear],'matched lost:',len(lost))
if __name__=='__main__':main()
