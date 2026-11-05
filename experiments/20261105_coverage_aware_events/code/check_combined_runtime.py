"""One121 integration check on already-verified dense input caches; no raw rebuild."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

from check_dense_runtime import read,lines,save,sha,group,event_key,window_key

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.dense_context_v001 import union_runtime as combined


def execute(output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    native_receipt=EXP/'analysis/runtime_replay_v001.json'
    assert read(native_receipt)['passed']
    dataset,run=EXP/'runs/dataset_v001',EXP/'runs/lofo_v001'
    old=ROOT/'experiments/20261104_event_decision_rebuild/runs/dataset_v002'
    window=ROOT/'experiments/20261104_event_presence_location'
    window_run=window/'runs/lofo_v001'
    allowed_path=ROOT/'experiments/20261102_research_foundation/data/development_videos.json'
    allowed=set(read(allowed_path)['video_ids'])
    source=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime'
    videos={r['clip_id']:r for r in read(source/'videos.json')['clips']}
    assert len(allowed)==121 and set(videos)==allowed
    index=lines(dataset/'index.jsonl')
    indexed=group(index,'video_id',allowed)
    windows=group(read(dataset/'windows.json'),'video_id',allowed)
    old_index=lines(old/'index.jsonl')
    old_indexed=group(old_index,'video_id',allowed)
    old_windows=group(read(window/'runs/dataset_v001/windows.json'),'video_id',allowed)
    observations=group(lines(source/'observations.jsonl'),'video_id',allowed)
    with np.load(dataset/'features.npz',allow_pickle=False) as archive:
        sequence,summary=archive['sequence'],archive['summary']
    dense_probability=np.load(run/'oof_probabilities.npy',allow_pickle=False)
    presence=np.load(window_run/'oof_presence_probabilities.npy',allow_pickle=False)
    location=np.load(window_run/'oof_location_logits.npy',allow_pickle=False)
    prediction_paths=dict(dense=run/'evaluation/dense_context/predictions.json',
        window=window_run/'evaluation/window_events/predictions.json',union=run/'evaluation/window_dense_union/predictions.json')
    expected={arm:group(read(path),'clip_id',allowed) for arm,path in prediction_paths.items()}
    original_build=combined.build_inputs
    build_calls=0
    def no_rebuild(*args,**kwargs):
        nonlocal build_calls
        build_calls+=1
        raise AssertionError('Cached integration must not rebuild dense native features')
    combined.build_inputs=no_rebuild
    checked,details,emitted,assets=set(),[],[],[]
    for fold in read(dataset/'folds.json')['folds']:
        paths=[]
        for directory in (run,window_run):
            folder=directory/'folds'/f"{fold['fold_id']:02d}"
            receipt=read(folder/'fit_result.json')
            weights,stats=folder/'model.pt',folder/'normalization.json'
            assert sha(weights)==receipt['model_sha256'] and sha(stats)==receipt['normalization_sha256']
            paths.extend([weights,stats])
        assets.append(dict(fold_id=fold['fold_id'],sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths}))
        runtime=combined.Runtime(*paths)
        for vid in sorted(fold['held_out_video_ids']):
            assert vid not in checked and vid not in fold['train_video_ids']
            rows=[r['row_index'] for r in indexed[vid]]
            remap={r:i for i,r in enumerate(rows)}
            pool=[{k:v for k,v in r.items() if k not in ('row_index','camera_family')} for r in indexed[vid]]
            local_windows=[dict(w,window_index=i,center_row_index=remap[w['center_row_index']],
                member_rows=[remap[j] for j in w['member_rows']]) for i,w in enumerate(windows[vid])]
            tick=time.perf_counter()
            actual=runtime.predict_from_inputs(videos[vid],observations[vid],pool,sequence[rows],summary[rows],
                local_windows,dict(video_id=vid,input_scope='Existing validated native feature cache'))
            elapsed=time.perf_counter()-tick
            old_rows=[r['row_index'] for r in old_indexed[vid]]
            old_wids=[w['window_index'] for w in old_windows[vid]]
            reference_parent=[{k:v for k,v in r.items() if k not in ('row_index','camera_family')} for r in old_indexed[vid]]
            parent_equal=actual['old_window_candidates']==reference_parent
            sparse_context_equal=([window_key(w,actual['old_window_candidates']) for w in actual['old_windows']]==
                                  [window_key(w,old_index) for w in old_windows[vid]])
            mapping_equal=[pool[i]['candidate_id'] for i in actual['parent_rows']]==[r['candidate_id'] for r in old_indexed[vid]]
            pairs=dict(dense=(actual['probabilities'],dense_probability[rows]),
                window_presence=(actual['presence_probabilities'],presence[old_wids]),
                window_location=(actual['location_logits'],location[old_rows]))
            diffs={name:float(np.max(np.abs(a-b))) if len(a) else 0. for name,(a,b) in pairs.items()}
            branches=dict(dense=actual['dense_events'],window=actual['window_events'],union=actual['events'])
            exact={arm:[event_key(r) for r in events]==[event_key(r) for r in expected[arm][vid]] for arm,events in branches.items()}
            origin_names={'old':'dense_context','window':'original_window'}
            origins=[(e['frame_id'],origin_names[e['selected_model']],sorted(origin_names[m] for m in e['available_models'])) for e in actual['events']]==\
                    [(e['frame_id'],e['selected_model'],e['available_models']) for e in expected['union'][vid]]
            details.append(dict(video_id=vid,fold_id=fold['fold_id'],dense_candidates=len(rows),
                sparse_candidates=len(old_rows),sparse_windows=len(actual['old_windows']),
                parent_candidate_dicts_exact=parent_equal,parent_contexts_exact=sparse_context_equal,parent_row_mapping_exact=mapping_equal,
                selected_frame_pts_xy_exact=exact,union_origins_exact=origins,maximum_absolute_differences=diffs,
                cached_entry_build_inputs_calls=actual['build_inputs_calls'],runtime_seconds=elapsed,
                output_counts={arm:len(events) for arm,events in branches.items()}))
            emitted.append(dict(video_id=vid,**branches));checked.add(vid)
    combined.build_inputs=original_build
    tolerances=dict(dense=2e-6,window_presence=2e-6,window_location=2e-5)
    passed=checked==allowed and build_calls==0 and all(r['parent_candidate_dicts_exact'] and r['parent_contexts_exact'] and
        r['parent_row_mapping_exact'] and all(r['selected_frame_pts_xy_exact'].values()) and r['union_origins_exact'] and
        r['cached_entry_build_inputs_calls']==0 and all(r['maximum_absolute_differences'][k]<=v for k,v in tolerances.items()) for r in details)
    with (output/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for item in emitted:
            stream.write(json.dumps(item,allow_nan=False)+'\n')
    inputs=[native_receipt,EXP/'deployment_protocol_v001.json',allowed_path,dataset/'index.jsonl',dataset/'windows.json',
        dataset/'folds.json',dataset/'features.npz',old/'index.jsonl',window/'runs/dataset_v001/windows.json',
        source/'videos.json',source/'observations.jsonl',run/'oof_probabilities.npy',window_run/'oof_presence_probabilities.npy',
        window_run/'oof_location_logits.npy']+list(prediction_paths.values())
    sources=[Path(__file__),EXP/'code/check_dense_runtime.py']+list((EXP/'versions/v001/participant/pingpang/participant/dense_context_v001').glob('*.py'))
    report=dict(passed=passed,processed_videos=len(checked),dense_candidate_rows=sum(r['dense_candidates'] for r in details),
        sparse_candidate_rows=sum(r['sparse_candidates'] for r in details),sparse_window_rows=sum(r['sparse_windows'] for r in details),
        all_parent_candidate_dicts_exact=all(r['parent_candidate_dicts_exact'] for r in details),
        all_parent_contexts_exact=all(r['parent_contexts_exact'] for r in details),
        all_parent_row_mappings_exact=all(r['parent_row_mapping_exact'] for r in details),
        selected_frame_pts_xy_exact={arm:all(r['selected_frame_pts_xy_exact'][arm] for r in details) for arm in expected},
        union_origins_exact=all(r['union_origins_exact'] for r in details),
        output_counts={arm:sum(r['output_counts'][arm] for r in details) for arm in expected},
        score_absolute_tolerances=tolerances,maximum_absolute_differences={k:max(r['maximum_absolute_differences'][k] for r in details) for k in tolerances},
        total_runtime_seconds=sum(r['runtime_seconds'] for r in details),dense_feature_build_calls=build_calls,
        dense_video_forward_calls=len(checked),old_window_video_forward_calls=len(checked),
        zero_candidate_videos=[r['video_id'] for r in details if not r['dense_candidates']],
        scope='One integration check from validated dense caches through both models and original sparse window rebuilding; no raw feature rebuild, video decoder or ball detector; not full FPS',
        raw_native_replays=0,GT_read=False,scoring_runs=0,training_runs=0,public15_used=False,protected33_used=False,
        videos=details,fold_assets=assets,input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},predictions_sha256=sha(output/'predictions.jsonl'))
    save(output/'report.json',report)
    return report


def main():
    output=EXP/'runs/combined_runtime_v001'
    summary=EXP/'analysis/combined_runtime_v001.json'
    if output.exists() or summary.exists():
        raise FileExistsError('Preserve previous outputs')
    output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(output/'run_status.json',status);tick=time.perf_counter()
    try:
        report=execute(output);save(summary,report)
        status.update(completed=True,exit_code=0 if report['passed'] else 1)
        message=json.dumps({k:v for k,v in report.items() if k not in ('videos','fold_assets','source_sha256','input_sha256')})
        (output/'console.log').write_text(message+'\n',encoding='utf-8');print(message,flush=True)
    except BaseException:
        status['error']=traceback.format_exc();(output/'console.log').write_text(status['error'],encoding='utf-8');raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(output/'run_status.json',status);(output/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')
    return status['exit_code']


if __name__=='__main__':
    raise SystemExit(main())
