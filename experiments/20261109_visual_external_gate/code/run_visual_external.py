"""Run the frozen visual shortlist on the existing external130 media."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import run_deadline_public as deadline


api = deadline.api
EXTERNAL_ROOT = Path('/mnt/storage/experiments/20261109_external130_fixed_comparison/'
                     'server_batches/external130_v001/bundle/input/external130')
VISUAL_PLAN_SHA = '6496012d769e47fec95cf9b9761a8ab497e0cced3734cb37b01aec169f50af50'
BACKUP_IDS = {'EXT_RV2_001', 'EXT_RV2_019', 'EXT_RV2_031', 'EXT_RV2_067', 'EXT_RV2_078'}
RECOVERY_ID = 'EXT_RV_028'
PREVIOUS_BACKUP = Path('/mnt/storage/experiments/20261109_visual_external_gate/'
                       'server_batches/external_v001/bundle/backup_media')


def check(bundle, workspace=None):
    payload = api.verify_payload(bundle)
    api.exact(bundle / 'source_plan.json', deadline.BASE_PLAN_SHA)
    api.exact(bundle / 'visual_plan.json', VISUAL_PLAN_SHA)
    api.exact(bundle / 'protocol_v001.json', payload['protocol_sha256'])
    external = api.read(bundle / 'source_plan.json')
    visual = api.read(bundle / 'visual_plan.json')
    channel, = (arm for arm in external['arms'] if arm['name'] == 'CHANNEL_TABLE')
    deadline.require(channel in visual['arms'] and external['engine'] == visual['engine'],
                     'Public visual arm and external channel arm do not share the frozen base')
    plan = dict(arms=[channel], order=['VISUAL_SHORTLIST'], engine=external['engine'],
                visual_overlay=visual['visual_overlay'])
    api.verify_sources(plan, workspace)
    for row in plan['visual_overlay']:
        api.exact(api.contained(bundle / 'visual_overlay', row['path']), row['sha256'], row['bytes'])
    if workspace is None:
        engine = plan['engine']
        api.exact(Path(engine['server_path']), engine['sha256'], engine['bytes'])
    data = external['data']
    api.exact(bundle / 'manifest.json', data['manifest_sha256'])
    rows = api.read(bundle / 'manifest.json')['videos']
    expected = [(r['video_id'], r['n_frames']) for r in rows]
    deadline.require(len(expected) == 130 and sum(n for _, n in expected) == 16126
                     and [vid for vid, _ in expected] == data['video_ids'], 'External130 scope changed')
    media = Path(workspace) / data['original_directory'] if workspace else EXTERNAL_ROOT
    recovery = payload.get('recover_previous_backup', False)
    backup_root = ((Path(workspace) / 'experiments/20261109_visual_external_gate/runs/packet_v001/bundle/backup_media')
                   if workspace else PREVIOUS_BACKUP) if recovery else bundle / 'backup_media'
    selected = []
    for clip, row in zip(data['clips'], rows):
        deadline.require(all(clip[k] == row[k] for k in ('video_id', 'path', 'n_frames', 'width', 'height', 'fps')),
                         'External clip metadata changed')
        path = api.contained(media, clip['path'])
        vid = clip['video_id']
        if vid in BACKUP_IDS or (recovery and vid == RECOVERY_ID):
            spare = api.contained(bundle / 'backup_media' if vid == RECOVERY_ID else backup_root, clip['path'])
            api.exact(spare, clip['sha256'], clip['bytes'])
            if not path.is_file() or path.stat().st_size != clip['bytes']:
                path = spare
        api.exact(path, clip['sha256'], clip['bytes'])
        selected.append((clip, path))
    return plan, data, expected, selected


def stage_media(bundle, media, selected):
    media.mkdir()
    shutil.copyfile(bundle / 'manifest.json', media / 'manifest.json')
    for clip, source in selected:
        target = api.contained(media, clip['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        api.exact(target, clip['sha256'], clip['bytes'])
    return media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, required=True)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and (args.local_workspace or sys.platform != 'linux'):
        parser.error('Only the Linux GPU server can run inference')
    bundle = args.bundle_root.resolve()
    plan, data, expected, selected = check(bundle, args.local_workspace)
    if not args.output:
        print('External130 media, engine reference and fixed visual plan validated; no inference', flush=True)
        return
    output = args.output.resolve()
    deadline.require(not output.is_relative_to(bundle), 'Write outputs outside the sealed bundle')
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(completed=False, exit_code=1, arms=[], pid=os.getpid(),
                   engine_sha256=plan['engine']['sha256'], plan_sha256=api.sha(bundle / 'visual_plan.json'),
                   protocol_sha256=api.sha(bundle / 'protocol_v001.json'),
                   started_utc=datetime.now(timezone.utc).isoformat())
    api.save(output / 'batch_receipt.json', receipt)
    try:
        # Stage outside the output tree so result collection never sees raw media.
        media = stage_media(bundle, bundle.parent / 'staged_media', selected)
        deadline.execute(bundle, output, plan, expected, receipt, media=media,
                         manifest_sha=data['manifest_sha256'], timeout=900)
        api.verify_payload(bundle)
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter()-started, ended_utc=datetime.now(timezone.utc).isoformat())
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
