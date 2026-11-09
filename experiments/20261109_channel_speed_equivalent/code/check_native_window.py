"""Benchmark the exact CHANNEL_TABLE view builder on authorized cached observations."""
from collections import defaultdict
import cProfile
import json
from pathlib import Path
import pstats
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / 'experiments'
RUNTIME = (EXPERIMENTS / '20261108_branch_consolidation/runs/packet_v001/bundle/version'
           / 'participant/pingpang')
RESERVOIR = EXPERIMENTS / '20261103_dual_path_rebuild/runs/reservoir_v001/runtime'
CHANNELS = (EXPERIMENTS / '20261107_pose_gap_runtime/runs/server_full_runtime_v001'
            / 'collection_20261107T130024049993Z/extracted/runs/runtime_and_channels_v001'
            / 'ball_channels/native_frame_channels.jsonl')
DEVELOPMENT = EXPERIMENTS / '20261102_research_foundation/data/development_videos.json'
LOGS = (EXPERIMENTS / '20261109_channel_external_retrain/runs/server_full_runtime_v001'
        / 'collection_20261109T130130316888Z/extracted/runs/evaluation_v001')

sys.path.insert(0, str(RUNTIME))
from participant.channel_adaptation_v001 import inputs
from participant.channel_adaptation_v001.selector import replace_observations
from native_window_features import features


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def group(path, allowed):
    result = defaultdict(list)
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                assert row['video_id'] in allowed, path
                result[row['video_id']].append(row)
    return result


def build(args, extractor):
    previous = inputs._features
    inputs._features = extractor
    try:
        started = perf_counter()
        result = inputs.build_view_inputs(*args, view='augmented')
        return result, perf_counter() - started
    finally:
        inputs._features = previous


def check_equal(original, local):
    original_pool, original_x, original_z, original_windows, original_diagnostics = original['inputs']
    local_pool, local_x, local_z, local_windows, local_diagnostics = local['inputs']
    assert original_pool == local_pool and original_windows == local_windows
    assert original_diagnostics == local_diagnostics
    assert original_x.shape == local_x.shape and original_x.tobytes() == local_x.tobytes()
    assert original_z.shape == local_z.shape and original_z.tobytes() == local_z.tobytes()
    assert {k: v for k, v in original.items() if k != 'inputs'} == {
        k: v for k, v in local.items() if k != 'inputs'}


def logged_timing(relative):
    run = LOGS / relative
    statuses = read(run / 'run_status.json')['videos']
    decision = [read(run / 'channel_adaptation_v001' / (row['video_id'] + '.json'))
                for row in statuses]
    frames = sum(row['frames'] for row in statuses)
    total = sum(row['sec'] for row in statuses)
    decision_sec = sum(row['decision_seconds'] for row in decision)
    return dict(videos=len(statuses), frames=frames, inference_seconds=total,
                decode_seconds=sum(row['decode_sec'] for row in statuses),
                solution_seconds=sum(row['solution_sec'] for row in statuses),
                total_event_decision_seconds=decision_sec, decision_ms_per_frame=1000 * decision_sec / frames)


def main():
    allowed = set(read(DEVELOPMENT)['video_ids'])
    videos = {video['clip_id']: video for video in read(RESERVOIR / 'videos.json')['clips']}
    originals = group(RESERVOIR / 'observations.jsonl', allowed)
    anchors = group(RESERVOIR / 'candidates.jsonl', allowed)
    channels = group(CHANNELS, allowed)
    assert len(allowed) == 121 and set(videos) == set(originals) == set(channels) == allowed
    by_video = []
    original_feature_extractor = inputs._features
    longest = []
    for i, vid in enumerate(sorted(allowed)):
        video, original = videos[vid], originals[vid]
        augmented, _ = replace_observations(video, original, channels[vid])
        args = (video, original, augmented, anchors[vid])
        arms = (original_feature_extractor, features)
        results = {arm: build(args, arm) for arm in (arms if i % 2 == 0 else reversed(arms))}
        baseline, original_sec = results[original_feature_extractor]
        local, local_sec = results[features]
        check_equal(baseline, local)
        by_video.append(dict(video_id=vid, frames=video['frame_count'],
                             candidates=len(local['inputs'][0]), original_seconds=original_sec,
                             local_seconds=local_sec))
        if len(longest) < 3 or args[0]['frame_count'] > longest[-1][0]['frame_count']:
            longest = sorted([*longest, args], key=lambda v: -v[0]['frame_count'])[:3]
    totals = {k: sum(row[k] for row in by_video)
              for k in ('frames', 'candidates', 'original_seconds', 'local_seconds')}
    totals.update(videos=len(by_video), improvement_ms_per_frame=
                  1000 * (totals['original_seconds'] - totals['local_seconds']) / totals['frames'])
    profiles = {}
    for name, arm in (('original', original_feature_extractor), ('local', features)):
        profile = cProfile.Profile()
        for args in longest:
            profile.runcall(build, args, arm)
        stats = pstats.Stats(profile)
        entries = {fn[2]: {'calls': values[1], 'self_seconds': values[2], 'cumulative_seconds': values[3]}
                   for fn, values in stats.stats.items()
                   if Path(fn[0]).name == 'native_features.py' and fn[2] in {'extract_candidate', '_nearest_slot'}}
        profiles[name] = dict(total_profiled_seconds=stats.total_tt, **entries)
    print(json.dumps(dict(totals=totals, profiles_on_longest_three=profiles,
                          logged={relative: logged_timing(relative)
                                  for relative in ('public15/A1', 'public15/A2', 'external_holdout/A')},
                          per_video=by_video), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
