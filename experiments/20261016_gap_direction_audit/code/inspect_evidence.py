"""Read-only structural diagnostics; no model, threshold search, or new score."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone, timedelta
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
inputs = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    inputs[str(p.relative_to(ROOT))] = sha(p)
    return json.loads(p.read_text(encoding='utf-8'))

def stats(xs):
    return dict(n=len(xs), median=float(np.median(xs)), p90=float(np.percentile(xs,90)), maximum=max(xs)) if xs else dict(n=0)

def main():
    out=EXP/'analysis/structural_evidence_v002.json'
    if out.exists():raise FileExistsError(out)
    started=datetime.now(timezone(timedelta(hours=8))).isoformat()
    audit=ROOT/'experiments/20261016_gap_error_audit/analysis'
    events=read(audit/'cases.json')+read(audit/'controls.json')
    base=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A/diagnostics'
    zrows=[];videos=[]
    for p in sorted(base.glob('*_events.json')):
        d=read(p);video=p.name.removesuffix('_events.json');z=d['automatic_z'];est=defaultdict(list);votes=defaultdict(list);interior=defaultdict(list)
        for w in z['windows']:
            if w['status']!='inferred':continue
            fs=w['frames'];zs=w['z_bottom_m'];assert len(fs)==len(zs)
            for k,(f,v) in enumerate(zip(fs,zs)):
                est[f].append(float(v))
                if 2<=k<len(fs)-2:
                    interior[f].append(float(v))
                    valley=bool(zs[k]-zs[k-2]<0<zs[k+2]-zs[k] and zs[k]<=zs[k-1] and zs[k]<zs[k+1])
                    votes[f].append(valley)
        videos.append(dict(video_id=video,status=z['status'],inferred_windows=sum(w['status']=='inferred' for w in z['windows']),
            repeated_frame_z_range_m=stats([max(v)-min(v) for v in est.values() if len(v)>1])))
        for e in events:
            if e['event']['video_id']!=video:continue
            f=e['event']['frame_id'];vs=est[f];vv=votes[f]
            zrows.append(dict(id=e['id'],kind=e['kind'],frame_id=f,video_id=video,estimates=len(vs),
                z_range_m=max(vs)-min(vs) if len(vs)>1 else None,
                interior_z_range_m=max(interior[f])-min(interior[f]) if len(interior[f])>1 else None,
                median_z_m=float(np.median(vs)) if vs else None,
                interior_valley_votes=vv,origins=e.get('origins',[])))
    bykind={}
    for kind in ('TP','FP','FN'):
        rows=[r for r in zrows if r['kind']==kind]
        bykind[kind]=dict(total=len(rows),z_range_m=stats([r['z_range_m'] for r in rows if r['z_range_m'] is not None]),
            interior_z_range_m=stats([r['interior_z_range_m'] for r in rows if r['interior_z_range_m'] is not None]),
            multiple_interior_votes=sum(len(r['interior_valley_votes'])>1 for r in rows),
            disagreeing_interior_votes=sum(len(set(r['interior_valley_votes']))>1 for r in rows))
    # All four historical captures, fixed original .7 threshold. Exclude padded centers.
    cap=ROOT/'experiments/20261014_combo_conflict_heatmap/runs/capture_v001/capture'
    heatvideos=[];multi=[]
    for folder in sorted(cap.glob('v*')):
        s=read(folder/'summary.json');counts=Counter();maxdist=[]
        for p in sorted((folder/'heatmaps').glob('input_*.npy')):
            fid=int(p.stem.split('_')[-1]);inputs[str(p.relative_to(ROOT))]=sha(p)
            h=np.load(p,allow_pickle=False);assert h.shape==(288,512),h.shape
            if fid in s['padded_center_input_frame_ids']:continue
            counts['real_heatmaps']+=1;mask=(h>.7).astype(np.uint8)
            n,labels=cv2.connectedComponents(mask,connectivity=8)
            if n==1:continue
            counts['nonempty']+=1
            if n<=2:continue
            counts['multiple_components']+=1;ys,xs=np.nonzero(mask);ww=h[ys,xs].astype(np.float64)
            cx=float((xs*ww).sum()/ww.sum());cy=float((ys*ww).sum()/ww.sum())
            comps=[]
            for i in range(1,n):
                yy,xx=np.nonzero(labels==i);w=h[yy,xx].astype(np.float64)
                comps.append(dict(x=float((xx*w).sum()/w.sum()),y=float((yy*w).sum()/w.sum()),pixels=len(xx),mass=float(w.sum())))
            dist=min(np.hypot(c['x']-cx,c['y']-cy) for c in comps);maxdist.append(float(dist))
            on=bool(mask[min(287,round(cy)),min(511,round(cx))]);counts['centroid_off_mask']+=not on
            multi.append(dict(video_id=folder.name,input_frame=fid,observed_frame=fid-1,components=comps,
                all_pixel_centroid=[cx,cy],centroid_on_threshold_mask=on,nearest_component_distance_heat_px=float(dist)))
        heatvideos.append(dict(video_id=folder.name,counts=dict(counts),centroid_distance_heat_px=stats(maxdist)))
    result=dict(started_at=started,finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        scope='Historical public development diagnostics, no causal or improvement claim; no new model forward, training, GT labels, server, or score. Z windows correlated. Four heatmap clips selected historically for errors, not representative.',
        z_by_kind=bykind,z_by_video=videos,z_events=zrows,heat_by_video=heatvideos,multiple_component_frames=multi,
        input_sha256=inputs,script_sha256=sha(Path(__file__)))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(z_by_kind=bykind,heat_by_video=heatvideos),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
