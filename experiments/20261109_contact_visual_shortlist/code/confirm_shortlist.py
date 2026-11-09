"""Replay two sealed variants on one common 33-clip capture, then score strict/40 ms."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
ROOT = EXPERIMENTS.parent
RGB = EXPERIMENTS / '20261109_contact_visual_evidence'
FIT = EXP / 'runs/deploy_fit_v001'
RUNTIME = (EXPERIMENTS / '20261108_final_pair_confirmation33/runs/packet_v001/bundle/versions'
           / 'CHANNEL_TABLE/participant/pingpang')
CAPTURE_CODE = EXPERIMENTS / '20261109_channel_external_retrain/code/capture_solution.py'
PRIORS = (EXPERIMENTS / '20261109_channel_external_retrain/runs/server_full_runtime_v001'
          / 'collection_20261109T130130316888Z/extracted/runs/evaluation_v001'
          / 'confirmation33/A/table_guard_v001/channel_adaptation_v001')
INDEX = (EXPERIMENTS / '20261107_confirmation33_fixed_comparison/runs/data_v001'
         / 'input/native33/native_index.json')
ALLOW = EXPERIMENTS / '20261102_research_foundation/data/protected_videos.json'
SCORING = EXPERIMENTS / '20261108_final_pair_confirmation33/protocol_v001.json'
VISUAL = RGB / 'versions/v001/participant/pingpang/participant/contact_visual_v001'
MODEL = FIT / 'deployment/model.pt'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def weights():
    root = RUNTIME / 'participant/weights'
    heads = [root / f'channel_adaptation_v001/{head}/{file}' for head in ('dense', 'window')
             for file in ('model.pt', 'normalization.json')]
    return heads, root / 'masked_gap_v001/model.json'


def fixed_paths(clips):
    heads, gap = weights()
    source = [Path(__file__).resolve(), EXP / 'protocol_v001.json', EXP / 'code/extract_shortlist_rgb.py',
              EXP / 'code/capture_local.py', RGB / 'code/replay_visual_pair.py', RGB / 'code/build_rgb_inputs.py',
              VISUAL / 'model.py', VISUAL / 'shortlist.py']
    source.extend((RUNTIME / 'participant').rglob('*.py'))
    return [*source, CAPTURE_CODE, INDEX, INDEX.with_name('manifest.json'), ALLOW, SCORING,
            *heads, gap, MODEL, FIT / 'run_status.json', RUNTIME / 'participant/weights/ball.onnx',
            *(PRIORS / f'{vid}.json' for vid in clips)]


def prepare(captures, clips, out):
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(RUNTIME))
    sys.path.insert(0, str(RGB / 'code'))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    from participant.table_guard_v001.prior import Config, select
    from replay_visual_pair import dense_with_visual
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events

    shortlist = module('fixed_visual_shortlist', VISUAL / 'shortlist.py')
    model_api = module('fixed_visual_head', VISUAL / 'model.py')
    visual = model_api.ContactVisualModel().eval()
    visual.load_state_dict(torch.load(MODEL, map_location='cpu', weights_only=True)['model_state_dict'])
    heads, gap_path = weights()
    runtime, gap, config = Runtime(*heads), GapRuntime(gap_path), Config()
    radius = runtime.minimum_separation_seconds
    states, requests = {}, []
    if {p.stem for p in captures.glob('*.json')} != set(clips):
        raise ValueError('Capture set differs from the exact sealed confirmation membership')
    for vid, clip in clips.items():
        payload = read(captures / f'{vid}.json')
        video, observations = payload['video'], payload['observations']
        for key in ('clip_id', 'width', 'height', 'frame_count', 'pts_seconds', 'media_sha256'):
            if video[key] != clip[key]:
                raise ValueError(f'{vid}: captured {key} differs from native index')
        augmented, _ = replace_observations(video, observations, payload['channels'])
        result = runtime.predict(video, observations, augmented, payload['candidates'])
        keys = set(shortlist.shortlist_ids(result['candidates'], result['probabilities'],
                                          result['dense_events'], result['window_events'], radius))
        for candidate in result['candidates']:
            key = candidate['candidate_id']
            if key in keys:
                obs = candidate['center_observation']
                requests.append(dict(video_id=vid, candidate_id=key, native_frame=candidate['native_frame'],
                                     x=obs['x'], y=obs['y']))
        prior = read(PRIORS / f'{vid}.json')['decision']['prior']
        states[vid] = video, observations, result, prior
    request_path = out / 'requests.json'
    write(request_path, requests)
    return states, request_path, (visual, gap, config, select, select_events, combine_events, dense_with_visual, radius)


def run_pair(args, clips):
    import torch

    out = args.output
    started = perf_counter()
    states, requests_path, operations = prepare(args.captures, clips, out)
    visual, gap, config, table_select, dense_select, combine, fuse, radius = operations
    requests = read(requests_path)
    scores = defaultdict(dict)
    if requests:
        cmd = [str(args.rgb_python), '-B', str(EXP / 'code/extract_shortlist_rgb.py'), '--index', str(INDEX),
               '--requests', str(requests_path), '--pyav-deps', str(args.pyav_deps)]
        with (out / 'rgb_console.log').open('w', encoding='utf-8') as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        rgb = np.load(out / 'rgb.npy', mmap_mode='r', allow_pickle=False)
        times = np.load(out / 'time_features.npy', allow_pickle=False)
        with torch.inference_mode():
            for start in range(0, len(requests), 256):
                stop = start + 256
                values = torch.softmax(visual(torch.from_numpy(rgb[start:stop].copy()),
                                              torch.from_numpy(times[start:stop])), -1).tolist()
                for row, value in zip(requests[start:stop], values):
                    scores[row['video_id']][row['candidate_id']] = value
    arms = {'A': [], 'B': []}
    for vid, (video, observations, result, prior) in states.items():
        pool, probabilities = result['candidates'], result['probabilities']
        fused, _ = fuse(pool, probabilities, scores[vid], 1e-8)
        dense = dense_select(pool, fused, minimum_separation_seconds=radius)
        enhanced = combine(dense, result['window_events'], minimum_separation_seconds=radius)
        for arm, events in (('A', result['events']), ('B', enhanced)):
            filled = gap.apply(video, observations, events)['events']
            final, _ = table_select(filled, prior, config)
            arms[arm].extend(dict(video_id=vid, **event) for event in final)
    files = {}
    for arm, rows in arms.items():
        path = out / f'{arm}_predictions.jsonl'
        with path.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        files[path.name] = sha(path)
    write(out / 'prediction_seal.json', dict(files=files, freeze_sha256=sha(out / 'freeze.json'),
          captures_sha256={vid: sha(args.captures / f'{vid}.json') for vid in clips},
          videos=len(clips), frames=sum(c['frame_count'] for c in clips.values()),
          candidates=sum(len(s[2]['candidates']) for s in states.values()), shortlist=len(requests),
          seconds=perf_counter()-started, backend='paired cached decisions from identical local ORT CPU capture'))


def score(out, clips):
    seal = read(out / 'prediction_seal.json')
    if (seal['freeze_sha256'] != sha(out / 'freeze.json')
            or any(sha(out / name) != expected for name, expected in seal['files'].items())):
        raise ValueError('Predictions changed before scoring')
    refs = read(SCORING)['fixed_files']
    paths = {name: ROOT / refs[name]['path'] for name in ('timeline', 'scorer')}
    if any(sha(path) != refs[name]['sha256'] for name, path in paths.items()):
        raise ValueError('Previous sealed scorer/timeline changed')
    scorer = module('confirmation_time_scorer', paths['scorer'])
    timeline = read(paths['timeline'])
    clock = scorer.validate_timeline(timeline)
    if set(clock) != set(clips) or any(clock[vid]['pts_seconds'] != clip['pts_seconds'] for vid, clip in clips.items()):
        raise ValueError('Scoring timeline differs from captured native clock')
    results = {}
    for arm in ('A', 'B'):
        path = out / f'{arm}_predictions.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        rows = [dict(r, clip_id=r['video_id'], native_frame_id=r['frame_id']) for r in rows]
        results[arm] = {}
        for name, tolerance in (('strict', 0.0), ('tolerance40ms', 0.04)):
            scored = scorer.evaluate(timeline, rows, tolerance)
            write(out / f'{arm}_{name}.json', scored)
            results[arm][name] = scored['metrics_on_evaluable_regions']
    write(out / 'comparison.json', dict(results=results, prediction_seal_sha256=sha(out / 'prediction_seal.json')))
    print(results, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--captures', type=Path)
    parser.add_argument('--rgb-python', type=Path)
    parser.add_argument('--pyav-deps', type=Path)
    parser.add_argument('--seal-only', action='store_true')
    args = parser.parse_args()
    if not args.seal_only and not all((args.captures, args.rgb_python, args.pyav_deps)):
        parser.error('Execution needs captured observations and the RGB decoder environment')
    clips = {row['clip_id']: row for row in read(INDEX)['clips']}
    if len(clips) != 33 or set(clips) != set(read(ALLOW)['video_ids']):
        raise ValueError('Expected the original protected33 allowlist')
    seal_path = args.output / 'freeze.json'
    assets = {path.relative_to(ROOT).as_posix(): sha(path) for path in fixed_paths(clips)}
    if args.seal_only:
        fit = read(FIT / 'run_status.json')
        if not fit['completed'] or any(fit[key] for key in ('protected33_used', 'external130_used', 'public15_used')):
            raise ValueError('Expected frozen 121-only deployment weight')
        args.output.mkdir(parents=True, exist_ok=False)
        write(seal_path, dict(assets=assets, created_utc=datetime.now(timezone.utc).isoformat(),
              shortlist='open conflict bounds', fusion_visual_weight=.5, fit_scope='development121 only',
              protected33_use='user-authorized fixed A/B evaluation only'))
        print(f'Sealed confirmation plan: {sha(seal_path)}', flush=True)
        return
    if assets != read(seal_path)['assets'] or (args.output / 'prediction_seal.json').exists():
        raise ValueError('Changed or already evaluated fixed confirmation plan')
    run_pair(args, clips)
    score(args.output, clips)


if __name__ == '__main__':
    main()
