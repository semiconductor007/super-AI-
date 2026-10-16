"""Read frozen V2_A evidence; make review sheets, no model inference or tuning."""
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/20261016_gap_speed/runs/full_v001/V2_A'
DATA = ROOT / 'experiments/20261016_gap_speed/versions/v002/participant/pingpang/public_data'
OLD = ROOT / 'experiments/20261002_sg_timefit/runs/full_control/outputs/diagnostics'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def lines(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def dist(a,b): return math.hypot(a['x']-b['x'],a['y']-b['y'])

def main():
    out=EXP/'runs/review_v001';out.mkdir(parents=True,exist_ok=False)
    (out/'sheets').mkdir();(EXP/'analysis').mkdir(exist_ok=True)
    start=datetime.now().astimezone().isoformat()
    score=read(BASE/'score.json');pred=lines(BASE/'predictions.jsonl');gt=lines(DATA/'gt_public.jsonl')
    for name,p in [('predictions',BASE/'predictions.jsonl'),('ground_truth',DATA/'gt_public.jsonl'),('manifest',DATA/'manifest.json')]:
        assert sha(p)==score['inputs'][name]['sha256'],name
    seal=read(BASE.parent/'evidence_identity.json')
    # Latest result archive has already been verified; freeze the exact local inputs again.
    identities={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'score.json',BASE/'predictions.jsonl',DATA/'gt_public.jsonl',DATA/'manifest.json']}
    videos=read(ROOT/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')
    cases=[];controls=[]
    for v in score['per_video']:
        vid=v['video_id'];diagpath=BASE/'diagnostics'/f'{vid}_events.json';d=read(diagpath)
        identities[str(diagpath.relative_to(ROOT))]=sha(diagpath)
        def make(kind,idx):
            e=dict((pred if kind!='FN' else gt)[idx-1]);f=e['frame_id']
            valid=[(i+1,g) for i,g in enumerate(gt) if g['video_id']==vid and g['valid']]
            near=sorted(valid,key=lambda z:(abs(f-z[1]['frame_id']),dist(e,z[1])))[:3]
            origins=[]
            for label,es in [('B0',d['baseline_events']),('E03',d['additions']),('2D',d['automatic_z']['current_2d']),('direct_z',d['automatic_z']['events']),('z_joint',d['z_joint_v001']['additions'])]:
                if any(x['frame_id']==f for x in es):origins.append(label)
            return dict(id=f'{kind}_{vid}_{f:03d}',kind=kind,line=idx,angle=v['angle'],event=e,origins=origins,
                        nearest_gt=[dict(line=i,frame=g['frame_id'],dt=f-g['frame_id'],distance_px=dist(e,g),missed=i in v['fn_gt_lines']) for i,g in near],
                        reference_frame=d['automatic_z']['reference_frame'])
        cases.extend(make('FP',i) for i in v['fp_prediction_lines'])
        cases.extend(make('FN',i) for i in v['fn_gt_lines'])
        controls.extend(make('TP',m['prediction_line']) for m in v['matches'])
    assert len(cases)==41 and len(controls)==78
    for video in videos:
        vid=video['video_id'];p=Path(video['path']);assert sha(p)==video['expected_sha256'];identities[str(p.relative_to(ROOT))]=sha(p)
        cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
        while True:
            ok,f=cap.read()
            if not ok:break
            frames.append(f)
        cap.release();expected=next(v['n_frames'] for v in score['per_video'] if v['video_id']==vid)
        assert len(frames)==expected and abs(fps-25)<0.01,(vid,len(frames),fps)
        d=read(BASE/'diagnostics'/f'{vid}_events.json')
        det={r['observed_frame_id']:r['detection'] for r in d['raw_detections'] if not r['center_is_padding']}
        op=OLD/f'{vid}_events.json';od=read(op);poses=od['diagnostics']['candidate_filter']['poses'];identities[str(op.relative_to(ROOT))]=sha(op)
        entries=[c for c in cases+controls if c['event']['video_id']==vid]
        for c in entries:
            e=c['event'];center=e['frame_id'];h,w=frames[0].shape[:2]
            c['pose_exact_frame_available']=str(center) in poses
            c['old_pose_nearest_frames']=sorted(map(int,poses),key=lambda f:abs(f-center))[:3]
            c['nearby_raw']=[dict(frame=f,detection=det.get(f)) for f in range(max(0,center-4),min(len(frames),center+5))]
            # Source and center crops: source frame IDs are zero-based manifest frame IDs.
            x0=int(max(0,min(w-720,e['x']-360)));y0=int(max(0,min(h-480,e['y']-240)))
            tiles=[]
            for f in range(center-3,center+4):
                tile=np.zeros((264,360,3),np.uint8)
                if 0<=f<len(frames):
                    img=frames[f].copy();raw=det.get(f)
                    if raw:
                        cv2.circle(img,(int(raw['x']),int(raw['y'])),14,(0,255,255),2)
                    # White cross marks audited coordinate, fixed across the sequence.
                    cv2.drawMarker(img,(int(e['x']),int(e['y'])),(255,255,255),cv2.MARKER_CROSS,14,1)
                    tile[24:]=cv2.resize(img[y0:y0+480,x0:x0+720],(360,240))
                cv2.putText(tile,f'{c["id"]} f={f}',(4,17),0,.43,(255,255,255),1)
                tiles.append(tile)
            overview=np.zeros((264,360,3),np.uint8);image=frames[center].copy()
            cv2.rectangle(image,(x0,y0),(x0+720,y0+480),(0,255,255),3)
            overview[24:227]=cv2.resize(image,(360,203));cv2.putText(overview,'OVERVIEW (crop box)',(4,17),0,.5,(255,255,255),1)
            tiles.append(overview);sheet=np.concatenate([np.concatenate(tiles[:4],axis=1),np.concatenate(tiles[4:],axis=1)],axis=0)
            cv2.imwrite(str(out/'sheets'/f'{c["id"]}.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,93])
        # All true-positive central frames are reviewed as controls, not just selected successes.
        tp=[c for c in controls if c['event']['video_id']==vid]
        tiles=[]
        for c in tp:
            e=c['event'];img=frames[e['frame_id']].copy();cv2.circle(img,(int(e['x']),int(e['y'])),16,(0,255,255),3)
            tile=np.zeros((240,384,3),np.uint8);tile[24:]=cv2.resize(img,(384,216));cv2.putText(tile,c['id'],(4,18),0,.5,(255,255,255),1);tiles.append(tile)
        while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
        atlas=np.concatenate([np.concatenate(tiles[i:i+3],axis=1) for i in range(0,len(tiles),3)],axis=0)
        cv2.imwrite(str(out/'sheets'/f'TP_ATLAS_{vid}.jpg'),atlas)
    save(EXP/'analysis/cases.json',cases);save(EXP/'analysis/controls.json',controls)
    save(EXP/'analysis/inputs.json',identities)
    save(out/'run_status.json',dict(status='ok',started_at=start,ended_at=datetime.now().astimezone().isoformat(),errors=41,controls=78,model_forwards=0,training=0,frame_convention='zero-based, 25fps; yellow raw detection; white fixed reviewed coordinate'))
    (out/'exit_code.txt').write_bytes(b'0\n')
    for c in cases:print(c['id'],c['origins'],'near',c['nearest_gt'][0],'pose',c['pose_exact_frame_available'])

if __name__=='__main__':main()
