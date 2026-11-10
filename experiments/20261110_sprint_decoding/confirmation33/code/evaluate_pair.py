"""Fixed, authorized CHANNEL/BINARY_ONLY confirmation33 cached comparison."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parents[1]
OUT = EXP / 'confirmation33/runs/pair_v002'
OLD = ROOT / 'experiments/20261109_contact_visual_shortlist'
sys.path.insert(0, str(OLD / 'code'))
import confirm_shortlist as old
sys.path.insert(0, str(EXP / 'code'))
from decoding import decode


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
    return [(r['video_id'], r['frame_id'], r['pts_seconds'], r['x'], r['y']) for r in rows]


def main():
    import torch
    torch.set_num_threads(2)
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)
    status = dict(completed=False, exit_code=1, task='/root/sprint_geometry',
                  started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv)
    try:
        capture = OLD / 'runs/capture33_v001_merged'
        previous = OLD / 'runs/confirmation33_v001'
        previous_seal = read(previous / 'prediction_seal.json')
        clips = {r['clip_id']: r for r in read(old.INDEX)['clips']}
        allowed = set(read(old.ALLOW)['video_ids'])
        assert set(clips) == allowed == {p.stem for p in capture.glob('*.json')} and len(clips) == 33
        heads, gap_path = old.weights()
        fixed = [Path(__file__), EXP / 'code/decoding.py', EXP / 'protocol_v001.json',
                 old.INDEX, old.ALLOW, old.SCORING, old.CAPTURE_CODE, *heads, gap_path,
                 previous / 'prediction_seal.json', previous / 'A_predictions.jsonl']
        fixed += sorted((old.RUNTIME / 'participant').rglob('*.py'))
        fixed += [old.PRIORS / f'{vid}.json' for vid in clips]
        fixed += [capture / f'{vid}.json' for vid in clips]
        frozen = {p.relative_to(ROOT).as_posix(): sha(p) for p in fixed}
        assert all(sha(capture / f'{vid}.json') == previous_seal['captures_sha256'][vid] for vid in clips)
        assert sha(previous / 'A_predictions.jsonl') == previous_seal['files']['A_predictions.jsonl']
        save(OUT / 'freeze.json', dict(created_utc=datetime.now(timezone.utc).isoformat(), input_sha256=frozen,
             scope='Fixed evaluation only, no fitting or adjustment using retained33',
             arms=['CHANNEL_TABLE', 'BINARY_ONLY'], fixed_parameters=dict(late=False, binary=True, separation=0.08),
             original_weights='full121 deployment; no 154 activation',
             backend='existing CPU ONNX capture; CPU downstream replay, no speed claim'))
        sys.path.insert(0, str(old.RUNTIME))
        from participant.channel_adaptation_v001.runtime import Runtime
        from participant.channel_adaptation_v001.inputs import build_view_inputs
        from participant.channel_adaptation_v001.selector import replace_observations
        from participant.masked_gap_v001.runtime import Runtime as GapRuntime
        from participant.table_guard_v001.prior import Config, select
        runtime, gap, config = Runtime(*heads), GapRuntime(gap_path), Config()
        arms, receipts = {'CHANNEL_TABLE': [], 'BINARY_ONLY': []}, []
        candidate_count = 0
        for vid, clip in clips.items():
            payload = read(capture / f'{vid}.json')
            video, obs = payload['video'], payload['observations']
            assert all(video[k] == clip[k] for k in ('clip_id','width','height','frame_count','pts_seconds','media_sha256'))
            augmented, _ = replace_observations(video, obs, payload['channels'])
            prepared = build_view_inputs(video, obs, augmented, payload['candidates'], view='augmented')
            result = runtime.predict_prepared(prepared['inputs'], prepared['window_rows'], prepared['window_windows'])
            pool = result['candidates']
            candidate_count += len(pool)
            unchanged, _ = decode(pool, prepared['window_rows'], prepared['window_windows'],
                                  result['probabilities'], result['presence'], result['location_logits'],
                                  late=False, binary=False, separation=runtime.minimum_separation_seconds)
            assert unchanged == result['events']
            changed, receipt = decode(pool, prepared['window_rows'], prepared['window_windows'],
                                      result['probabilities'], result['presence'], result['location_logits'],
                                      late=False, binary=True, separation=runtime.minimum_separation_seconds)
            prior = read(old.PRIORS / f'{vid}.json')['decision']['prior']
            for arm, events in [('CHANNEL_TABLE', unchanged), ('BINARY_ONLY', changed)]:
                filled = gap.apply(video, obs, events)['events']
                final, table_receipt = select(filled, prior, config)
                arms[arm].extend(dict(event, video_id=vid) for event in final)
            receipts.append(dict(video_id=vid, **receipt))
        assert ids(arms['CHANNEL_TABLE']) == ids(lines(previous / 'A_predictions.jsonl'))
        files = {}
        for arm, rows in arms.items():
            path = OUT / f'{arm}_predictions.jsonl'
            with path.open('x', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            files[path.name] = sha(path)
        save(OUT / 'receipts.json', receipts)
        save(OUT / 'prediction_seal.json', dict(files=files, freeze_sha256=sha(OUT / 'freeze.json'),
             videos=33, frames=sum(c['frame_count'] for c in clips.values()), candidates=candidate_count,
             predictions_sealed_utc=datetime.now(timezone.utc).isoformat(), baseline_exact_reproduction=True))
        # First access to event labels happens after both fixed outputs have been saved and sealed.
        refs = read(old.SCORING)['fixed_files']
        paths = {k: ROOT / refs[k]['path'] for k in ('timeline','scorer')}
        assert all(sha(path) == refs[k]['sha256'] for k,path in paths.items())
        scorer = old.module('sprint_binary_fixed33_scorer', paths['scorer'])
        timeline = read(paths['timeline'])
        clock = scorer.validate_timeline(timeline)
        assert set(clock) == allowed and all(clock[v]['pts_seconds'] == clips[v]['pts_seconds'] for v in clips)
        metrics = {}
        for arm, rows in arms.items():
            metrics[arm] = {}
            converted = [dict(row, clip_id=row['video_id'], native_frame_id=row['frame_id']) for row in rows]
            for name, tolerance in [('strict',0.0),('tolerance40ms',0.04)]:
                score = scorer.evaluate(timeline,converted,tolerance)
                save(OUT / f'{arm}_{name}.json',score)
                metrics[arm][name] = score['metrics_on_evaluable_regions']
                if arm == 'CHANNEL_TABLE':
                    assert metrics[arm][name] == read(previous / f'A_{name}.json')['metrics_on_evaluable_regions']
        save(OUT / 'comparison.json',dict(metrics=metrics, baseline_predictions_and_metrics_reproduced=True,
             prediction_seal_sha256=sha(OUT / 'prediction_seal.json'),
             original_outputs=len(arms['CHANNEL_TABLE']), candidate_outputs=len(arms['BINARY_ONLY']),
             new_training=0, full_video_inference=0, protected33_evaluation_only=True))
        status.update(completed=True,exit_code=0)
        print(json.dumps(metrics,ensure_ascii=False),flush=True)
    except BaseException:
        (OUT / 'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-started)
        save(OUT / 'run_status.json',status)
        (OUT / 'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')


if __name__ == '__main__':
    main()
