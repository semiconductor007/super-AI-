"""One fixed reader-only ABBA comparison through the existing official batch."""
import argparse
import json
from pathlib import Path
import sys
import traceback

if not (Path(__file__).parent / 'server_pose_gap_batch.py').is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        'experiments/20261107_pose_gap_runtime/runs/packet_v002/bundle/code'))
import server_pose_gap_batch as parent
from public_heads_batch import save, sha

ARMS = {'POSE_OLD_A': 'participant.pose_gap_v001.solution:Solution',
        'POSE_FAST_A': 'participant.pose_decode_v001.solution:Solution',
        'POSE_FAST_B': 'participant.pose_decode_v001.solution:Solution',
        'POSE_OLD_B': 'participant.pose_gap_v001.solution:Solution'}


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = parent.verify_assets(bundle, allow_missing_external=allow_missing_external)
    if (plan['reader_change'] != dict(thread_type='FRAME', thread_count=4,
                                    scope='candidate RGB reader only')
            or plan['diagnostic_probe_executed'] is not False):
        raise ValueError('Fixed reader-only experiment differs')
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    result = parent.validate_decisions(folder, index, plan, arm)
    if arm.startswith('POSE_FAST'):
        info = parent.read(folder / 'run_status.json')['solution_info']['pose_decode']
        if (info['version'] != 'v001' or info['thread_type'] != 'FRAME' or info['thread_count'] != 4
                or info['reader'] != 'native_sequential_target_rgb' or info['full_video_rgb_cache']):
            raise ValueError('Wrong reader configuration executed')
    return result


parent.ARMS = ARMS
parent.previous.ARMS = ARMS
parent.previous.verify_assets = verify_assets
parent.previous.validate_decisions = validate_decisions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    code = parent.previous.main()
    if code or not args.execute:
        return code
    output = args.output.resolve()
    report = parent.read(output / 'batch_receipt.json')
    try:
        baseline = output / 'POSE_OLD_A'
        expected_predictions = (baseline / 'predictions.jsonl').read_bytes()
        expected_rgb = {(r['video_id'], d['frame_id']): (d['pts_seconds'], d['rgb_sha256'])
            for file in (baseline / 'pose_gap_v001').glob('*.json')
            for r in [parent.read(file)] for d in r['decisions']}
        comparisons = {}
        for arm in ARMS:
            folder = output / arm
            actual_rgb = {(r['video_id'], d['frame_id']): (d['pts_seconds'], d['rgb_sha256'])
                for file in (folder / 'pose_gap_v001').glob('*.json')
                for r in [parent.read(file)] for d in r['decisions']}
            same_output = (folder / 'predictions.jsonl').read_bytes() == expected_predictions
            comparisons[arm] = dict(predictions_byte_equal=same_output,
                target_rgb_pts_equal=actual_rgb == expected_rgb, target_frames=len(actual_rgb),
                predictions_sha256=sha(folder / 'predictions.jsonl'))
        report['reader_equivalence'] = comparisons
        if not all(r['predictions_byte_equal'] and r['target_rgb_pts_equal'] for r in comparisons.values()):
            raise ValueError('Reader comparison changed RGB/PTS or final predictions; preserve outputs')
        return 0
    except Exception as error:
        report.update(completed=False, exit_code=1, error=f'{type(error).__name__}: {error}',
                      traceback=traceback.format_exc())
        return 1
    finally:
        save(output / 'batch_receipt.json', report)


if __name__ == '__main__':
    raise SystemExit(main())
