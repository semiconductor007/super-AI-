"""One unscored00_001 cache prediction using actual deployment weights."""
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

from check_dense_runtime import read,lines,save,sha

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.dense_context_v001.union_runtime import Runtime


def execute(output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    vid='00_001'
    dataset=EXP/'runs/dataset_v001'
    source=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime'
    dense=EXP/'weights/dense_context_v001'
    window=ROOT/'experiments/20261105_union_event_decision/weights/event_window_v001'
    paths=[dense/'model.pt',dense/'normalization.json',window/'model.pt',window/'normalization.json']
    assert sha(paths[2])=='b6f495e2e13151dfd4877e86974b2fc42b34ac354596009dab940679de181eee'
    assert sha(paths[3])=='418059c84f9d534fa707656e033ce220be52d1242895e814009cb7903a1b2b6e'
    video=next(v for v in read(source/'videos.json')['clips'] if v['clip_id']==vid)
    observations=[r for r in lines(source/'observations.jsonl') if r['video_id']==vid]
    index=[r for r in lines(dataset/'index.jsonl') if r['video_id']==vid]
    rows=[r['row_index'] for r in index];remap={r:i for i,r in enumerate(rows)}
    pool=[{k:v for k,v in row.items() if k not in ('row_index','camera_family')} for row in index]
    windows=[w for w in read(dataset/'windows.json') if w['video_id']==vid]
    windows=[dict(w,window_index=i,center_row_index=remap[w['center_row_index']],member_rows=[remap[j] for j in w['member_rows']])
             for i,w in enumerate(windows)]
    with np.load(dataset/'features.npz',allow_pickle=False) as archive:
        sequence,summary=archive['sequence'][rows],archive['summary'][rows]
    started=time.perf_counter()
    runtime=Runtime(*paths)
    loaded=time.perf_counter()
    result=runtime.predict_from_inputs(video,observations,pool,sequence,summary,windows,
                                      dict(video_id=vid,input_scope='Existing validated dense native cache'))
    finished=time.perf_counter()
    by_frame={c['native_frame']:c for c in pool}
    valid=all(e['frame_id'] in by_frame and e['pts_seconds']==by_frame[e['frame_id']]['native_pts_seconds'] and
        e['x']==by_frame[e['frame_id']]['center_observation']['x'] and e['y']==by_frame[e['frame_id']]['center_observation']['y'] and
        all(math.isfinite(e[k]) for k in ('x','y','pts_seconds')) and 0<=e['x']<video['width'] and 0<=e['y']<video['height']
        for e in result['events'])
    save(output/'predictions.json',result['events'])
    sources=list((EXP/'versions/v001/participant/pingpang/participant/dense_context_v001').glob('*.py'))+[Path(__file__)]
    return dict(passed=valid and result['build_inputs_calls']==0,video_id=vid,strict_checkpoint_load=True,
        full_predict_from_inputs_completed=True,original_native_coordinates_and_pts_valid=valid,
        candidates=len(pool),sparse_candidates=len(result['old_window_candidates']),
        output_counts=dict(dense=len(result['dense_events']),window=len(result['window_events']),union=len(result['events'])),
        load_seconds=loaded-started,predict_seconds=finished-loaded,dense_feature_build_calls=result['build_inputs_calls'],
        assets={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},predictions_sha256=sha(output/'predictions.json'),
        scope='One actual deployment-weight compatibility prediction from validated00_001 cache; no GT score or video decode; not accuracy acceptance or FPS',
        GT_read=False,scoring_runs=0,training_runs=0,public15_used=False,protected33_used=False)


def main():
    output=EXP/'runs/deployment_runtime_compatibility_v001'
    summary=EXP/'analysis/deployment_runtime_compatibility_v001.json'
    if output.exists() or summary.exists():
        raise FileExistsError('Preserve previous output')
    output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(output/'run_status.json',status);started=time.perf_counter()
    try:
        report=execute(output);save(output/'report.json',report);save(summary,report)
        status.update(completed=True,exit_code=0 if report['passed'] else 1)
        message=json.dumps({k:v for k,v in report.items() if k not in ('assets','source_sha256')})
        (output/'console.log').write_text(message+'\n',encoding='utf-8');print(message,flush=True)
    except BaseException:
        status['error']=traceback.format_exc();(output/'console.log').write_text(status['error'],encoding='utf-8');raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-started)
        save(output/'run_status.json',status);(output/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')
    return status['exit_code']


if __name__=='__main__':
    raise SystemExit(main())
