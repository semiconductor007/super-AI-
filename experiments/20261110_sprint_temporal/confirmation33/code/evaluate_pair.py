"""Fixed CHANNEL/original-shape dense refit comparison on retained33 caches."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parents[1]
OUT = EXP / 'confirmation33/runs/pair_v001'
OLD = ROOT / 'experiments/20261109_contact_visual_shortlist'
sys.path.insert(0, str(OLD / 'code'))
import confirm_shortlist as old


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def ids(rows):
    return [(r['video_id'],r['frame_id'],r['pts_seconds'],r['x'],r['y']) for r in rows]


def main():
    import torch
    torch.set_num_threads(1)
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    status = dict(completed=False, exit_code=1, task='/root/sprint_temporal',
        started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv)
    try:
        capture = OLD / 'runs/capture33_v001_merged'
        previous = OLD / 'runs/confirmation33_v001'
        previous_seal = read(previous / 'prediction_seal.json')
        clips = {r['clip_id']:r for r in read(old.INDEX)['clips']}
        allowed = set(read(old.ALLOW)['video_ids'])
        assert set(clips) == allowed == {p.stem for p in capture.glob('*.json')} and len(clips)==33
        heads, gap_path = old.weights()
        merged = EXP / 'runs/deployment_control_v001/merged_dense'
        receipt = read(merged / 'receipt.json')
        assert receipt['base_weight_sha256'] == sha(heads[0])
        assert receipt['model_sha256'] == sha(merged / 'model.pt')
        assert receipt['normalization_sha256'] == sha(heads[1]) == sha(merged / 'normalization.json')
        fixed = [Path(__file__), EXP / 'confirmation33/protocol_v001.json', EXP / 'protocol_v001.json',
            old.INDEX,old.ALLOW,old.SCORING,old.CAPTURE_CODE,*heads,gap_path,
            merged / 'receipt.json',merged / 'model.pt',merged / 'normalization.json',
            previous / 'prediction_seal.json',previous / 'A_predictions.jsonl']
        fixed += sorted((old.RUNTIME / 'participant').rglob('*.py'))
        fixed += [old.PRIORS / f'{vid}.json' for vid in clips]
        fixed += [capture / f'{vid}.json' for vid in clips]
        frozen = {p.relative_to(ROOT).as_posix():sha(p) for p in fixed}
        assert all(sha(capture / f'{vid}.json') == previous_seal['captures_sha256'][vid] for vid in clips)
        assert sha(previous / 'A_predictions.jsonl') == previous_seal['files']['A_predictions.jsonl']
        save(OUT / 'freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),input_sha256=frozen,
            arms=['CHANNEL_TABLE','POOL_REFIT'],scope='Fixed evaluation only; no33 training or adjustment',
            backend='Existing CPU ONNX capture and downstream CPU replay; not full speed measurement'))
        sys.path.insert(0,str(old.RUNTIME))
        from participant.channel_adaptation_v001.runtime import Runtime
        from participant.channel_adaptation_v001.inputs import build_view_inputs
        from participant.channel_adaptation_v001.selector import replace_observations
        from participant.masked_gap_v001.runtime import Runtime as GapRuntime
        from participant.table_guard_v001.prior import Config,select
        runtimes = dict(CHANNEL_TABLE=Runtime(*heads),
            POOL_REFIT=Runtime(merged / 'model.pt',merged / 'normalization.json',*heads[2:]))
        gap,config = GapRuntime(gap_path),Config()
        arms={key:[] for key in runtimes}
        candidate_count=0
        for vid,clip in clips.items():
            payload=read(capture / f'{vid}.json')
            video,obs=payload['video'],payload['observations']
            assert all(video[k]==clip[k] for k in ('clip_id','width','height','frame_count','pts_seconds','media_sha256'))
            augmented,_=replace_observations(video,obs,payload['channels'])
            prepared=build_view_inputs(video,obs,augmented,payload['candidates'],view='augmented')
            prior=read(old.PRIORS / f'{vid}.json')['decision']['prior']
            candidate_count+=len(prepared['inputs'][0])
            for arm,runtime in runtimes.items():
                result=runtime.predict_prepared(prepared['inputs'],prepared['window_rows'],prepared['window_windows'])
                filled=gap.apply(video,obs,result['events'])['events']
                final,_=select(filled,prior,config)
                arms[arm].extend(dict(event,video_id=vid) for event in final)
        assert ids(arms['CHANNEL_TABLE'])==ids(lines(previous / 'A_predictions.jsonl'))
        files={}
        for arm,rows in arms.items():
            path=OUT / f'{arm}_predictions.jsonl'
            with path.open('x',encoding='utf-8') as stream:
                for row in rows:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            files[path.name]=sha(path)
        save(OUT / 'prediction_seal.json',dict(files=files,freeze_sha256=sha(OUT / 'freeze.json'),
            videos=33,candidates=candidate_count,predictions_sealed_utc=datetime.now(timezone.utc).isoformat(),
            baseline_exact_reproduction=True))
        refs=read(old.SCORING)['fixed_files']
        paths={k:ROOT / refs[k]['path'] for k in ('timeline','scorer')}
        assert all(sha(path)==refs[k]['sha256'] for k,path in paths.items())
        scorer=old.module('sprint_pool_fixed33_scorer',paths['scorer'])
        timeline=read(paths['timeline'])
        clock=scorer.validate_timeline(timeline)
        assert set(clock)==allowed and all(clock[v]['pts_seconds']==clips[v]['pts_seconds'] for v in clips)
        metrics={}
        for arm,rows in arms.items():
            metrics[arm]={}
            converted=[dict(row,clip_id=row['video_id'],native_frame_id=row['frame_id']) for row in rows]
            for name,tolerance in [('strict',0.0),('tolerance40ms',.04)]:
                result=scorer.evaluate(timeline,converted,tolerance)
                save(OUT / f'{arm}_{name}.json',result)
                metrics[arm][name]=result['metrics_on_evaluable_regions']
                if arm=='CHANNEL_TABLE':
                    assert metrics[arm][name]==read(previous / f'A_{name}.json')['metrics_on_evaluable_regions']
        save(OUT / 'comparison.json',dict(metrics=metrics,baseline_predictions_and_metrics_reproduced=True,
            prediction_seal_sha256=sha(OUT / 'prediction_seal.json'),protected33_evaluation_only=True,
            new_training=0,full_video_inference=0))
        status.update(completed=True,exit_code=0)
        print(json.dumps(metrics,ensure_ascii=False))
    except BaseException:
        (OUT / 'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-started)
        save(OUT / 'run_status.json',status)
        (OUT / 'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')


if __name__=='__main__':main()
