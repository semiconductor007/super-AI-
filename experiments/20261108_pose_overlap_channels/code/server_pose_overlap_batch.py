"""Fixed FRAME4 serial/overlap ABBA through the verified reader batch."""
from pathlib import Path
import sys

if not (Path(__file__).parent / 'server_pose_decode_batch.py').is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        'experiments/20261107_pose_decode_channels/runs/packet_v001/bundle/code'))
import server_pose_decode_batch as previous

ARMS = {'POSE_OLD_A': 'participant.pose_decode_v001.solution:Solution',
        'POSE_FAST_A': 'participant.pose_overlap_v001.solution:Solution',
        'POSE_FAST_B': 'participant.pose_overlap_v001.solution:Solution',
        'POSE_OLD_B': 'participant.pose_decode_v001.solution:Solution'}
OVERLAP = dict(version='v001', queue_capacity=1, decode_owner='worker',
               visual_owner='main', full_video_rgb_cache=False)


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = previous.verify_assets(bundle, allow_missing_external=allow_missing_external)
    if plan['overlap_change'] != OVERLAP:
        raise ValueError('Fixed overlap scope differs')
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    result = previous.validate_decisions(folder, index, plan, arm)
    if arm.startswith('POSE_FAST'):
        info = previous.parent.read(folder / 'run_status.json')['solution_info']['pose_overlap']
        if any(info.get(k) != v for k, v in OVERLAP.items()):
            raise ValueError('Wrong overlap reader executed')
        for path in (folder / 'pose_gap_v001').glob('*.json'):
            row = previous.parent.read(path)
            timing = row['timing_seconds']
            if (timing['producer_joined'] is not True
                    or timing['producer_started'] != bool(row['decisions'])
                    or timing['application_prefetch_frames'] != 1
                    or timing['application_rgb_frames_bound'] != 3
                    or timing['decode_rgb_seconds_semantics'] != 'producer_work_seconds_not_wall'):
                raise ValueError('Reader lifecycle or bounded buffering differs')
    return result


previous.ARMS = ARMS
previous.parent.ARMS = ARMS
previous.parent.previous.ARMS = ARMS
previous.parent.previous.verify_assets = verify_assets
previous.parent.previous.validate_decisions = validate_decisions


if __name__ == '__main__':
    raise SystemExit(previous.main())
