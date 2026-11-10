"""Check evidence replacement and new-center support using a real frozen view."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

from replay_probe import adapt, fixed, ROOT, EXP
from roi_inputs import update_inputs


def main():
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.dense_context_v001.candidates import DENSE_SOURCE
    h = fixed.h
    allowed = set(fixed.read(h.ALLOW)['video_ids'])
    videos = {v['clip_id']: v for v in fixed.read(h.RESERVOIR / 'runtime/videos.json')['clips']}
    obs = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    channels = h.grouped_jsonl(h.PROBE / 'native_frame_channels.jsonl', allowed)
    dense, window = (adapt.load_dataset(adapt.EXP / 'runs/dataset_v002' / kind) for kind in ('dense', 'window'))
    checks = []
    for vid in sorted(allowed):
        video = videos[vid]
        prepared = adapt.prepare_inputs(dense, window, vid, 'augmented')[:3]
        pool, sequence, summary, contexts, _ = prepared[0]
        missing = sorted(set(range(1, video['frame_count']-2)) - {r['native_frame'] for r in pool})
        if not pool or not missing:
            continue
        enriched, _ = replace_observations(video, obs[vid], channels[vid])
        before = deepcopy(prepared)
        original_obs = deepcopy(enriched)
        frame = pool[0]['native_frame']
        old = {k: pool[0]['center_observation'][k] for k in ('x', 'y', 'conf')}
        same, report = update_inputs(video, enriched, prepared, {frame: old})
        assert same is prepared and not report['changed_frames']
        changed_point = dict(old, x=(old['x']+1 if old['x']+1 < video['width'] else old['x']-1), conf=max(.8, old['conf']))
        changed, report = update_inputs(video, enriched, prepared, {frame: changed_point})
        assert report['changed_frames'] == [frame] and report['added_frames'] == []
        assert changed[1:] == prepared[1:] and changed[0][3] == contexts
        assert changed[0][0][0]['center_observation']['x'] == changed_point['x']
        added_frame = missing[0]
        expanded, report = update_inputs(video, enriched, prepared, {added_frame: changed_point})
        new_pool, _, _, new_windows, _ = expanded[0]
        assert report['added_frames'] == [added_frame] and len(new_pool) == len(pool)+1
        added_index = next(i for i, row in enumerate(new_pool) if row['native_frame'] == added_frame)
        assert new_pool[added_index]['sources'] == [DENSE_SOURCE]
        assert new_windows[added_index]['member_rows'] == [added_index]
        assert [new_pool[i]['candidate_id'] for i in expanded[1]] == [pool[i]['candidate_id'] for i in prepared[1]]
        for old_window in contexts:
            new_window = next(w for w in new_windows if w['center_frame'] == old_window['center_frame'])
            assert [new_pool[i]['native_frame'] for i in new_window['member_rows']] == [pool[i]['native_frame'] for i in old_window['member_rows']]
        try:
            update_inputs(video, enriched, prepared, {frame: dict(changed_point, conf=.74)})
        except ValueError:
            pass
        else:
            raise AssertionError('Unreliable replacement accepted')
        assert enriched == original_obs and prepared[0][0] == before[0][0]
        assert np.array_equal(sequence, before[0][1]) and np.array_equal(summary, before[0][2])
        checks = ['same_point_is_noop', 'reliable_point_replacement', 'existing_support_preserved',
                  'new_dense_singleton', 'parent_frame_identity_preserved', 'unreliable_rejected', 'originals_unchanged']
        result = dict(passed=True, video_id=vid, checks=checks, synthetic_coordinate_edits=True,
                      accuracy_claim=False, new_model_forward_calls=0)
        fixed.write(EXP / 'analysis/roi_input_check_v001.json', result)
        print(result)
        break
    assert checks, 'No suitable frozen view for adapter checks'


if __name__ == '__main__':
    main()
