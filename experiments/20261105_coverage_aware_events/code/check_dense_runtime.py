"""One native121 replay of dense runtime; no GT, training or event scoring."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(EXP/'versions/v001/participant/pingpang'))
from participant.dense_context_v001 import runtime as shared
from participant.event_union_v001.runtime import combine_events


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(rows,key,allowed):
    result=defaultdict(list)
    for row in rows:
        assert row[key] in allowed
        result[row[key]].append(row)
    return result


def event_key(row):
    return row['frame_id'],row['pts_seconds'],row['x'],row['y']


def window_key(window,pool):
    return (window['window_id'],window['center_frame'],window['start_time'],window['end_time'],window['segment_id'],
        tuple(pool[i]['candidate_id'] for i in window['member_rows']))


def execute(dataset,training_run,output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset,training_run=dataset.resolve(),training_run.resolve()
    state=read(training_run/'run_status.json')
    assert state['completed'] and state['exit_code']==0 and state['fits_completed']==10
    allowed_path=ROOT/'experiments/20261102_research_foundation/data/development_videos.json'
    allowed=set(read(allowed_path)['video_ids'])
    source=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime'
    videos={row['clip_id']:row for row in read(source/'videos.json')['clips']}
    assert len(allowed)==121 and set(videos)==allowed
    index=lines(dataset/'index.jsonl')
    assert len(index)==17028
    indexed=group(index,'video_id',allowed)
    windows=group(read(dataset/'windows.json'),'video_id',allowed)
    observations=group(lines(source/'observations.jsonl'),'video_id',allowed)
    originals=group(lines(source/'candidates.jsonl'),'video_id',allowed)
    probabilities=np.load(training_run/'oof_probabilities.npy',allow_pickle=False)
    with np.load(dataset/'features.npz',allow_pickle=False) as archive:
        expected_sequence,expected_summary=archive['sequence'],archive['summary']
    prediction_paths={arm:training_run/'evaluation'/arm/'predictions.json'
                      for arm in ('dense_context','window_dense_union')}
    expected={arm:group(read(path),'clip_id',allowed) for arm,path in prediction_paths.items()}
    fixed_window_path=ROOT/'experiments/20261104_event_presence_location/runs/lofo_v001/evaluation/window_events/predictions.json'
    fixed_window=group(read(fixed_window_path),'clip_id',allowed)
    original_build=shared.build_inputs
    calls=0
    last_inputs=None
    def counted(*args,**kwargs):
        nonlocal calls,last_inputs
        calls+=1
        last_inputs=original_build(*args,**kwargs)
        return last_inputs
    shared.build_inputs=counted
    details,emitted,assets,checked=[],[],[],set()
    for fold in read(dataset/'folds.json')['folds']:
        folder=training_run/'folds'/f"{fold['fold_id']:02d}"
        weights,stats=folder/'model.pt',folder/'normalization.json'
        receipt=read(folder/'fit_result.json')
        assert sha(weights)==receipt['model_sha256'] and sha(stats)==receipt['normalization_sha256']
        assets.append(dict(fold_id=fold['fold_id'],sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (weights,stats)}))
        runtime=shared.Runtime(weights,stats)
        for vid in sorted(fold['held_out_video_ids']):
            assert vid not in checked and vid not in fold['train_video_ids']
            before=calls;tick=time.perf_counter()
            actual=runtime.predict(videos[vid],observations[vid],originals[vid])
            elapsed=time.perf_counter()-tick
            rows=[r['row_index'] for r in indexed[vid]]
            expected_candidates=[{k:v for k,v in row.items() if k not in ('row_index','camera_family')} for row in indexed[vid]]
            candidates_equal=actual['candidates']==expected_candidates
            windows_equal=([window_key(w,actual['candidates']) for w in actual['windows']]==
                           [window_key(w,index) for w in windows[vid]])
            sequence_equal=np.array_equal(last_inputs[1],expected_sequence[rows])
            summary_equal=np.array_equal(last_inputs[2],expected_summary[rows])
            diff=float(np.max(np.abs(actual['probabilities']-probabilities[rows]))) if rows else 0.
            union=combine_events(actual['events'],fixed_window[vid])
            branches=dict(dense_context=actual['events'],window_dense_union=union)
            exact={arm:[event_key(e) for e in events]==[event_key(e) for e in expected[arm][vid]] for arm,events in branches.items()}
            details.append(dict(video_id=vid,fold_id=fold['fold_id'],candidates=len(rows),windows=len(actual['windows']),
                candidate_dicts_exact=candidates_equal,windows_exact=windows_equal,raw_sequence_exact=sequence_equal,
                raw_summary_exact=summary_equal,all_candidates_scored=len(actual['probabilities'])==len(rows),
                selected_frame_pts_xy_exact=exact,maximum_probability_difference=diff,
                build_inputs_calls=calls-before,output_counts={arm:len(events) for arm,events in branches.items()},runtime_seconds=elapsed))
            emitted.append(dict(video_id=vid,**branches));checked.add(vid)
    shared.build_inputs=original_build
    passed=checked==allowed and all(r['candidate_dicts_exact'] and r['windows_exact'] and r['raw_sequence_exact'] and
        r['raw_summary_exact'] and r['all_candidates_scored'] and all(r['selected_frame_pts_xy_exact'].values()) and
        r['maximum_probability_difference']<=2e-6 and r['build_inputs_calls']==1 for r in details)
    with (output/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for item in emitted:
            stream.write(json.dumps(item,allow_nan=False)+'\n')
    inputs=[EXP/'protocol_v001.json',allowed_path,training_run/'run_status.json',training_run/'oof_probabilities.npy',
        dataset/'index.jsonl',dataset/'windows.json',dataset/'folds.json',dataset/'features.npz',
        source/'videos.json',source/'observations.jsonl',source/'candidates.jsonl',fixed_window_path]+list(prediction_paths.values())
    sources=[Path(__file__)]+list((EXP/'versions/v001/participant/pingpang/participant/dense_context_v001').glob('*.py'))
    sources.append(EXP/'versions/v001/participant/pingpang/participant/event_union_v001/runtime.py')
    report=dict(passed=passed,processed_videos=len(checked),candidate_rows=sum(r['candidates'] for r in details),
        window_rows=sum(r['windows'] for r in details),all_candidate_dicts_exact=all(r['candidate_dicts_exact'] for r in details),
        all_windows_exact=all(r['windows_exact'] for r in details),all_raw_sequence_exact=all(r['raw_sequence_exact'] for r in details),
        all_raw_summary_exact=all(r['raw_summary_exact'] for r in details),all_candidates_scored=all(r['all_candidates_scored'] for r in details),
        selected_frame_pts_xy_exact={arm:all(r['selected_frame_pts_xy_exact'][arm] for r in details) for arm in expected},
        output_counts={arm:sum(r['output_counts'][arm] for r in details) for arm in expected},probability_absolute_tolerance=2e-6,
        maximum_probability_difference=max(r['maximum_probability_difference'] for r in details),total_build_inputs_calls=calls,
        total_runtime_seconds=sum(r['runtime_seconds'] for r in details),zero_candidate_videos=[r['video_id'] for r in details if not r['candidates']],
        union_scope='Deterministic merge with existing sparse fixed-window predictions; no old expert forward or integrated union entry acceptance',
        scope='Cached native observations through dense candidate/features/context and classifier; excludes decoder/detector; not full FPS',
        GT_read=False,scoring_runs=0,training_runs=0,public15_used=False,protected33_used=False,videos=details,fold_assets=assets,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        predictions_sha256=sha(output/'predictions.jsonl'))
    save(output/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=EXP/'runs/dataset_v001')
    parser.add_argument('--training-run',type=Path,default=EXP/'runs/lofo_v001')
    parser.add_argument('--output',type=Path,default=EXP/'runs/runtime_replay_v001')
    parser.add_argument('--summary',type=Path,default=EXP/'analysis/runtime_replay_v001.json')
    args=parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError('Preserve previous output')
    args.output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(args.output/'run_status.json',status);tick=time.perf_counter()
    try:
        report=execute(args.dataset,args.training_run,args.output)
        save(args.summary,report);status.update(completed=True,exit_code=0 if report['passed'] else 1)
        message=json.dumps({k:v for k,v in report.items() if k not in ('videos','fold_assets','input_sha256','source_sha256')})
        (args.output/'console.log').write_text(message+'\n',encoding='utf-8');print(message,flush=True)
    except BaseException:
        status['error']=traceback.format_exc();(args.output/'console.log').write_text(status['error'],encoding='utf-8');raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(args.output/'run_status.json',status);(args.output/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')
    return status['exit_code']


if __name__=='__main__':
    raise SystemExit(main())
