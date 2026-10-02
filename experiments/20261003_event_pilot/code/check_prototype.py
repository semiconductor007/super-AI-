"""Read frozen traces to check dense event-head coverage and CPU engineering cost."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261003_event_pilot'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.temporal_event_v1.features import make_windows
from participant.temporal_event_v1.model import ARCHITECTURE, TemporalEventHead


def main():
    target=EXP/'analysis/prototype_check.json'
    assert not target.exists(), 'Refusing to replace completed prototype check'
    torch.set_num_threads(2);torch.manual_seed(20261003)
    model=TemporalEventHead().eval()
    source=ROOT/'experiments/20261002_sg_timefit/runs/full_control/outputs/diagnostics'
    videos={};total=0;coordinate_masks={}
    with torch.inference_mode():
        for path in sorted(source.glob('*_track.jsonl')):
            track=[json.loads(line) for line in path.read_text().splitlines()]
            # This diagnostic input is the official 25fps public set, not mixed-FPS training clips.
            times=np.arange(len(track))/25
            f,coords,known=make_windows(track,times,1920,1080)
            batch=torch.from_numpy(f)
            logits=model(batch)
            assert logits.shape==(len(track),3) and torch.isfinite(logits).all()
            videos[path.stem.removesuffix('_track')]=dict(frames=len(track),all_frames_scored=True,
                coordinate_evidence_frames=int(known.sum()),feature_bytes=f.nbytes)
            coordinate_masks[path.stem.removesuffix('_track')]=known
            total+=len(track)
        warm=torch.zeros(128,13,16)
        for _ in range(5):model(warm)
        durations=[]
        for _ in range(20):
            start=time.perf_counter();model(warm);durations.append((time.perf_counter()-start)*1000/128)
    fn=json.loads((ROOT/'experiments/20261002_architecture_review/analysis/fn_cases.json').read_text())
    # Schema is resolved explicitly below rather than treating metadata as a sample.
    cases=fn if isinstance(fn,list) else fn.get('cases',fn.get('fn_cases'))
    assert isinstance(cases,list) and len(cases)==20, 'Unexpected review FN schema'
    coverage=[]
    for case in cases:
        vid,fid=case['video_id'],case['frame_id']
        assert vid in videos and 0<=fid<videos[vid]['frames']
        coverage.append(dict(video_id=vid,frame_id=fid,score_exists=True,
                             coordinate_evidence_exists=bool(coordinate_masks[vid][fid])))
    result=dict(status='UNTRAINED PROTOTYPE CONTRACT CHECK ONLY',architecture=ARCHITECTURE,
                parameter_count=sum(p.numel() for p in model.parameters()),videos=videos,total_frames=total,
                all_original_frames_have_logits=True,old_missed_events=20,old_missed_event_coverage=coverage,
                cpu_head_only_ms_per_frame_median=float(np.median(durations)),
                timing_scope='CPU random-head batch128 only; excludes detector/features/video IO; NOT full inference FPS',
                accuracy_measured=False,training_runs=0,production_predictions_generated=False,
                checkpoint_created=False,adopted=False)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='videos'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
