"""Seal the fixed reader-only ABBA job after the local reader checks pass."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PRIOR = ROOT / 'experiments/20261107_pose_decode_channels/runs/packet_v001/bundle'
PRIOR_MANIFEST_SHA = 'ba9298fd5c80f9aac6b5972311a7219412f4c3392a97bde0ad19da94929c2754'
PRIOR_PLAN_SHA = 'a4c3cc8c8dad0632a40793257ef03256e83f73a96509d5bb19db032d456570f9'
VERSION = EXP / 'versions/v001/participant'
READER = VERSION / 'pingpang/participant/pose_overlap_v001'
SERVER_BASE = '/mnt/storage/experiments/20261108_pose_overlap_channels/server_batches/overlap_public15_v001'
RUN_OUTPUT = 'runs/overlap_public15_v001'
ARMS = {'POSE_OLD_A': 'participant.pose_decode_v001.solution:Solution',
        'POSE_FAST_A': 'participant.pose_overlap_v001.solution:Solution',
        'POSE_FAST_B': 'participant.pose_overlap_v001.solution:Solution',
        'POSE_OLD_B': 'participant.pose_decode_v001.solution:Solution'}
READER_CHANGE = dict(thread_type='FRAME', thread_count=4, scope='candidate RGB reader only')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(path, expected):
    if sha(path) != expected:
        raise ValueError('File identity differs: ' + str(path))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/packet_v001')
    parser.add_argument('--reader-receipt', type=Path, default=EXP / 'analysis/overlap_checks_v001.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve existing packet output')
    checks = read(args.reader_receipt)
    if (checks.get('passed') is not True or checks.get('completed') is not True
            or checks.get('all_rgb_pts_exact') is not True
            or checks.get('prior_cached_all_rgb_equal') is not True
            or checks.get('targets_checked') != 1289 or checks.get('cases_checked') != 136
            or not checks.get('source_sha256')):
        raise ValueError('Reader content and lifecycle checks must pass first')
    sources = sorted(READER.glob('*.py'))
    if {p.name for p in sources} != {'reader.py', 'solution.py'}:
        raise ValueError('Expected exactly the two reader-only runtime additions')
    for source in sources:
        exact(source, checks['source_sha256'][source.relative_to(ROOT).as_posix()])
    exact(PRIOR / 'PAYLOAD_MANIFEST.json', PRIOR_MANIFEST_SHA)
    exact(PRIOR / 'data/full_runtime_plan.json', PRIOR_PLAN_SHA)
    inventory = read(PRIOR / 'PAYLOAD_MANIFEST.json')
    if len(inventory['files']) != 215 or inventory['GT_event_files'] or inventory['protected33_used']:
        raise ValueError('Frozen parent payload or data boundary differs')
    files = {}
    for row in inventory['files']:
        source = PRIOR / row['path']
        exact(source, row['sha256'])
        if source.stat().st_size != row['bytes']:
            raise ValueError('Frozen parent file size differs')
        if row['path'] != 'data/full_runtime_plan.json':
            files[row['path']] = source
    additions = {'version/participant/' + p.relative_to(VERSION).as_posix(): p for p in sources}
    additions['code/server_pose_overlap_batch.py'] = EXP / 'code/server_pose_overlap_batch.py'
    if set(additions) & set(files):
        raise ValueError('Reader additions collide with frozen parent')
    files.update(additions)
    plan = deepcopy(read(PRIOR / 'data/full_runtime_plan.json'))
    heads = plan['head_assets']['DENSE_UNION']
    plan.update(schema='pose_overlap_public15_abba.v1', created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), head_assets=dict(DENSE_UNION=heads, **{arm:heads for arm in ARMS}),
        model_runs=4, runs_per_arm=1, per_arm_seconds=600, launcher_seconds=1800,
        reader_change=READER_CHANGE, overlap_change=dict(version='v001', queue_capacity=1,
            decode_owner='worker', visual_owner='main', full_video_rgb_cache=False), diagnostic_probe_executed=False,
        inputs='Public15 reader-only ABBA; inherited native121 probe metadata/code retained for hash verification, never executed.',
        estimated_open_minutes=[10,15], estimate_basis='Four public15 complete runs and transfer/checks; estimate only.',
        timing=dict(primary='Official inference FPS; prepare/infer/total and process wall separately',
                    stages='Producer decode work, consumer wait, total pose wall; overlapping components must not be added',
                    resources='Existing process-tree RSS and GPU0 samples',
                    comparison='Fixed ABBA; require exact target RGB/PTS and predictions across all four arms'),
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,
        frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        reader_checks_receipt_sha256=sha(args.reader_receipt),
        new_reader_source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources})
    sys.path.insert(0, str(PRIOR / 'code'))
    spec = importlib.util.spec_from_file_location('reader_packet_batch', EXP / 'code/server_pose_overlap_batch.py')
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    if batch.ARMS != ARMS:
        raise ValueError('Server arm order or entrypoints differ')
    args.output.mkdir(parents=True)
    bundle = args.output / 'bundle'
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle / 'data/full_runtime_plan.json', plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    manifest = dict(inventory, schema='pose_overlap_packet.v1', files=rows,
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA, diagnostic_probe_executed=False)
    save(bundle / 'PAYLOAD_MANIFEST.json', manifest)
    batch.verify_assets(bundle, allow_missing_external=True)
    archive = args.output / 'pose_overlap_public15_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for row in rows:
            zipped.write(bundle / row['path'], row['path'])
        zipped.write(bundle / 'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as zipped:
        expected = {row['path'] for row in rows} | {'PAYLOAD_MANIFEST.json'}
        if zipped.testzip() is not None or len(zipped.namelist()) != len(expected) or set(zipped.namelist()) != expected:
            raise ValueError('ZIP CRC or membership differs')
        for row in rows:
            if hashlib.sha256(zipped.read(row['path'])).hexdigest() != row['sha256']:
                raise ValueError('ZIP member hash differs')
        zipped.extractall(args.output / 'fresh_unpack')  # Only the locally assembled verified member set.
    batch.verify_assets(args.output / 'fresh_unpack', allow_missing_external=True)
    command = [sys.executable, '-B', str(bundle / 'code/server_pose_overlap_batch.py'),
               '--bundle-root', str(bundle), '--output', str(args.output / 'plan_check')]
    result = subprocess.run(command, capture_output=True, text=True)
    (args.output / 'plan_check.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Local plan-only validation failed')
    check = read(args.output / 'plan_check/batch_receipt.json')
    if not check['plan_validated'] or check['model_runs_started'] != 0:
        raise ValueError('Plan-only check failed or started model execution')
    execute = ['python','-u','-B','bundle/code/server_pose_overlap_batch.py','--bundle-root','bundle',
               '--output',RUN_OUTPUT,'--execute']
    receipt = dict(completed=True, archive=str(archive.resolve()), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), files=len(rows), external_assets=inventory['external_assets'],
        payload_manifest_sha256=sha(bundle / 'PAYLOAD_MANIFEST.json'), plan_sha256=sha(bundle / 'data/full_runtime_plan.json'),
        server_base=SERVER_BASE, execute_command=execute, launcher_timeout_seconds=1800,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
            (Path(__file__),EXP/'code/server_pose_overlap_batch.py',EXP/'code/overlap_runtime_transport.py')},
        reader_checks_receipt_sha256=sha(args.reader_receipt), server_connections=0,
        model_calls=0, scoring_runs=0, diagnostic_probe_executed=False, local_plan_only_exit_code=0)
    save(args.output / 'receipt.json', receipt)
    save(EXP / 'analysis' / ('packet_preparation_' + args.output.name.removeprefix('packet_') + '.json'), receipt)
    save(args.output / 'job.json', dict(server_base=SERVER_BASE,
        archive_local_path=archive.relative_to(ROOT).as_posix(), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), verify_command=['python','-B','code/server_pose_overlap_batch.py',
            '--bundle-root','.','--output','../deploy_plan_only'], execute_command=execute,
        status_paths=[RUN_OUTPUT + '/batch_receipt.json'], timeout_seconds=1800))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
