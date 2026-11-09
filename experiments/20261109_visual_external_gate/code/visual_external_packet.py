"""Package and transfer one external130 visual arm, reusing sealed base files."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import zipfile


CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
PUBLIC = EXP.parent / '20261109_deadline_visual_release'
PUBLIC_BUNDLE = PUBLIC / 'runs/packet_v002/bundle'
EXTERNAL = EXP.parent / '20261109_external130_fixed_comparison/runs/packet_v001/bundle'
TRANSPORT = EXP.parent / '20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
FIXED = dict(server_base='/mnt/storage/experiments/20261109_visual_external_gate/server_batches/external_v001',
             timeout_seconds=1800,
             verify_command=['python', '-B', 'code/run_visual_external.py', '--bundle-root', '.'],
             execute_command=['python', '-u', '-B', 'bundle/code/run_visual_external.py', '--bundle-root', 'bundle',
                              '--output', 'runs/external_v001'],
             status_paths=['runs/external_v001/batch_receipt.json'])
RECOVERY = dict(FIXED, server_base=FIXED['server_base'].removesuffix('external_v001') + 'external_v002')

sys.path.insert(0, str(EXTERNAL / 'code'))
sys.path.insert(0, str(PUBLIC / 'code'))
from run_visual_external import api, BACKUP_IDS, RECOVERY_ID, check


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def prepare(packet, repair):
    if not packet.is_relative_to(EXP / 'runs') or packet.exists():
        raise ValueError('Use a new packet directory within the experiment runs')
    api.verify_payload(PUBLIC_BUNDLE)
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    data = api.read(EXTERNAL / 'runtime_plan_v001.json')['data']
    copy(EXTERNAL / 'runtime_plan_v001.json', bundle / 'source_plan.json')
    copy(PUBLIC_BUNDLE / 'plan.json', bundle / 'visual_plan.json')
    copy(EXP / 'protocol_v001.json', bundle / 'protocol_v001.json')
    copy(EXTERNAL / data['input_directory'] / 'manifest.json', bundle / 'manifest.json')
    for source in (CODE / 'run_visual_external.py', PUBLIC / 'code/run_deadline_public.py',
                   EXTERNAL / 'code/run_external130_batch.py', EXTERNAL / 'code/public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    shutil.copytree(PUBLIC_BUNDLE / 'visual_overlay', bundle / 'visual_overlay')
    bundle_media_ids = {RECOVERY_ID} if repair else BACKUP_IDS
    for clip in data['clips']:
        if clip['video_id'] in bundle_media_ids:
            copy(api.contained(ROOT / data['original_directory'], clip['path']),
                 api.contained(bundle / 'backup_media', clip['path']))
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False, files=files, recover_previous_backup=repair,
             protocol_sha256=api.sha(bundle / 'protocol_v001.json')))
    _, _, expected, _ = check(bundle, ROOT)
    archive = packet / 'visual_external_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [row['path'] for row in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(RECOVERY if repair else FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
                                     archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(f'{len(expected)} clips verified. {archive.stat().st_size} bytes, SHA256 {api.sha(archive)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--repair', action='store_true', help='Reuse the first upload and add the one confirmed missing original')
    args, remaining = parser.parse_known_args()
    if args.prepare:
        if remaining:
            parser.error('--prepare takes only the new packet path')
        prepare(args.prepare.resolve(), args.repair)
        return
    api.exact(TRANSPORT, TRANSPORT_SHA)
    spec = importlib.util.spec_from_file_location('external_visual_transport', TRANSPORT)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, RECOVERY if args.repair else FIXED
    sys.argv = [sys.argv[0], *remaining]
    transport.main()


if __name__ == '__main__':
    main()
