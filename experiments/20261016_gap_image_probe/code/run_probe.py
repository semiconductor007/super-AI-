"""Freeze source/config before scanning 110 unlabeled saved final events."""
import hashlib
import json
import sys
import time
from pathlib import Path
from datetime import datetime
import cv2
from probe import CONFIG,event_evidence

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def main():
    out=EXP/'runs/probe_v001';out.mkdir(parents=True,exist_ok=False);(EXP/'analysis').mkdir(exist_ok=True)
    videos=read(ROOT/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')
    predictions=[json.loads(s) for s in (BASE/'predictions.jsonl').read_text().splitlines()]
    assert sha(BASE/'predictions.jsonl')=='4a97b76143d2df587eff23b537330c6dd7a8bf089782032b0837784ebf5ac4a8'
    frozen=dict(started_at=datetime.now().astimezone().isoformat(),config=CONFIG,source_hashes={p.name:sha(p) for p in (EXP/'code').glob('*.py')},
                prediction_sha256=sha(BASE/'predictions.jsonl'),video_hashes={v['video_id']:v['expected_sha256'] for v in videos},
                hypothesis='Three independently aligned detected positions coincide with persistent image structures, with no resolved foreground change.',
                scope='Public-development diagnostic. Prior audit used these clips. No GT read in probe.',
                acceptance='Synthetic true balls must never be proposed for rejection; all 78 current TP must be preserved. If unresolved or TP lost, stop without threshold retuning or GPU.',
                production_changes=False,model_forwards=0,training=0,server_access=False)
    assert not (EXP/'protocol.json').exists();save(EXP/'protocol.json',frozen)
    state=dict(status='running',started_at=frozen['started_at']);save(out/'run_status.json',state)
    results=[];timings=[];cv2.setNumThreads(1)
    try:
        for v in videos:
            path=Path(v['path']);assert sha(path)==v['expected_sha256'];vid=v['video_id']
            diagpath=BASE/'diagnostics'/f'{vid}_events.json';d=read(diagpath)
            raw={r['observed_frame_id']:r['detection'] for r in d['raw_detections'] if not r['center_is_padding']}
            regs={r['frame_id']:r for r in d['automatic_z']['registration']}
            cap=cv2.VideoCapture(str(path));gray={};t=time.perf_counter()
            while True:
                ok,img=cap.read()
                if not ok:break
                gray[len(gray)]=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(960,540))
            cap.release();assert len(gray)==d['processed_frames']
            decoding=time.perf_counter()-t;t=time.perf_counter();count=0
            for event in [p for p in predictions if p['video_id']==vid]:
                protected=event in [dict(video_id=vid,**p) for p in d['automatic_z']['events']]
                evidence=event_evidence(event,raw,regs,gray,1920,1080,direct_z=protected)
                results.append(dict(event=event,evidence=evidence));count+=1
            timings.append(dict(video_id=vid,frames=len(gray),events=count,decode_cpu_seconds=decoding,probe_cpu_seconds=time.perf_counter()-t,diagnostic_sha256=sha(diagpath)))
            save(out/'progress.json',dict(completed_videos=len(timings),events=len(results)))
            print(vid,count,'proposed',sum(r['evidence']['proposal_reject'] for r in results if r['event']['video_id']==vid),flush=True)
        assert len(results)==110
        save(out/'events.json',results);save(out/'timings.json',timings)
        state.update(status='ok',exit_code=0,events=110,model_forwards=0,GT_read=False)
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex));raise
    finally:state['finished_at']=datetime.now().astimezone().isoformat();save(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
