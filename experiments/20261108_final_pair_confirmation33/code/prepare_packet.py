"""Package unchanged branch snapshots and original native33 for one fixed pair."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import run_final_pair as runner

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SOURCE = ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle'
OLD = ROOT/'experiments/20261107_confirmation33_fixed_comparison'
DATA = OLD/'runs/data_v001'
read, exact, sha, require = runner.read, runner.exact, runner.sha, runner.require
SERVER_BASE = '/mnt/storage/experiments/20261108_final_pair_confirmation33/server_batches/final_pair_v001'
EXECUTE = ['python', '-u', '-B', 'bundle/code/run_final_pair.py', '--bundle-root', 'bundle',
           '--output', 'runs/final_pair_v001', '--execute']
VERIFY = ['python', '-B', 'code/run_final_pair.py', '--bundle-root', '.', '--output', '../deploy_plan_only']


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    runner.save(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP/'runs/packet_v001')
    args = parser.parse_args()
    args.output = args.output.resolve()
    require(not args.output.exists(), 'Preserve an existing packet')
    exact(EXP/'protocol_v001.json', runner.PROTOCOL_SHA)
    exact(SOURCE/'PAYLOAD_MANIFEST.json', runner.SOURCE_MANIFEST_SHA)
    exact(SOURCE/'data/full_runtime_plan.json', runner.SOURCE_PLAN_SHA)
    exact(DATA/'data_manifest.json', runner.legacy.DATA_MANIFEST_SHA)
    inventory, data = read(SOURCE/'PAYLOAD_MANIFEST.json'), read(DATA/'data_manifest.json')
    old = read(OLD/'candidates_v001.json')
    template = next(a for a in old['arms'] if a['name'] == 'MASKED_GAP')
    prefix = 'version/participant/'
    members = [r for r in inventory['files']+inventory['external_assets'] if r['path'].startswith(prefix)]
    arm_files = [dict(path=r['path'][len(prefix):], bytes=r['bytes'], sha256=r['sha256']) for r in members]
    files, arms, external_copies = {}, [], []
    for name, entrypoint in runner.ARMS.items():
        arm = dict(deepcopy(template), name=name, entrypoint=entrypoint, files=arm_files,
                   source_runtime=SOURCE.relative_to(ROOT).as_posix()+'/version/participant',
                   source_manifest=SOURCE.relative_to(ROOT).as_posix()+'/PAYLOAD_MANIFEST.json',
                   source_manifest_sha256=runner.SOURCE_MANIFEST_SHA,
                   confirmation_history='Current frozen pair evaluation; no training or tuning on retained33')
        arms.append(arm)
        for row, member in zip(members, arm_files):
            source = SOURCE/row['path']
            if not source.is_file():
                source = OLD/'runs/packet_v001/bundle/versions/MASKED_GAP/participant'/member['path']
                external_copies.append(dict(arm=name, path=member['path'], source=str(source), sha256=row['sha256']))
            exact(source, row['sha256'], row['bytes'])
            files['versions/'+name+'/participant/'+member['path']] = source
    candidates = dict(schema='final_pair_candidates.v1', arms=arms, protocol_sha256=runner.PROTOCOL_SHA,
        source_payload_manifest_sha256=runner.SOURCE_MANIFEST_SHA, engine=old['engine'],
        protocol=dict(decoder='cpu', model_backend='tensorrt', visible_gpus='0', runs_per_arm=1,
                      force_25FPS=False, no_training_or_parameter_tuning=True))
    native = DATA/data['input_directory']
    exact(native/'manifest.json', data['manifest_sha256'])
    files['input/native33/manifest.json'] = native/'manifest.json'
    for clip in data['clips']:
        source = native/clip['path']
        exact(source, clip['media_sha256'], clip['bytes'])
        files['input/native33/'+clip['path']] = source
    files.update({'data_manifest.json': DATA/'data_manifest.json', 'protocol_v001.json': EXP/'protocol_v001.json',
        'source/PAYLOAD_MANIFEST.json': SOURCE/'PAYLOAD_MANIFEST.json',
        'source/full_runtime_plan.json': SOURCE/'data/full_runtime_plan.json',
        'code/run_fixed33_batch.py': OLD/'code/run_fixed33_batch.py',
        'code/run_final_pair.py': EXP/'code/run_final_pair.py', 'rules/AGENTS.md': ROOT/'AGENTS.md'})
    for row in inventory['files']:
        if row['path'].startswith('code/'):
            exact(SOURCE/row['path'], row['sha256'], row['bytes'])
            files[row['path']] = SOURCE/row['path']
    bundle = args.output/'bundle'
    for name, source in files.items():
        target = bundle/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle/'candidates_v001.json', candidates)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json', dict(schema='final_pair33_packet.v1', files=rows, external_assets=[],
        external_engine=old['engine'], labels_included=False, videos=33, frames=3912, runtime_arms=2,
        protocol_sha256=runner.PROTOCOL_SHA, candidates_sha256=sha(bundle/'candidates_v001.json'),
        source_payload_manifest_sha256=runner.SOURCE_MANIFEST_SHA))
    archive = args.output/'final_pair33_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for row in rows:
            zipped.write(bundle/row['path'], row['path'])
        zipped.write(bundle/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as zipped:
        wanted = {r['path'] for r in rows} | {'PAYLOAD_MANIFEST.json'}
        require(zipped.testzip() is None and len(zipped.namelist()) == len(wanted)
                and set(zipped.namelist()) == wanted, 'ZIP CRC/members differ')
        require(all(hashlib.sha256(zipped.read(r['path'])).hexdigest() == r['sha256'] for r in rows),
                'ZIP member hash differs')
    checked = subprocess.run([sys.executable, '-B', str(bundle/'code/run_final_pair.py'),
        '--bundle-root', str(bundle), '--output', str(args.output/'plan_check')], capture_output=True, text=True)
    (args.output/'plan_check.log').write_text(checked.stdout+checked.stderr, encoding='utf-8')
    require(checked.returncode == 0, 'Local plan-only failed')
    check = read(args.output/'plan_check/batch_receipt.json')
    require(check['plan_validated'] and check['model_runs_started'] == 0, 'Plan-only unexpectedly ran models')
    job = dict(server_base=SERVER_BASE, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive), verify_command=VERIFY,
        execute_command=EXECUTE, status_paths=['runs/final_pair_v001/batch_receipt.json'], timeout_seconds=1800)
    save(args.output/'job.json', job)
    receipt = dict(completed=True, **job, archive=str(archive), files=len(rows),
        candidates_sha256=sha(bundle/'candidates_v001.json'), protocol_sha256=runner.PROTOCOL_SHA,
        data_manifest_sha256=runner.legacy.DATA_MANIFEST_SHA,
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'), table_weights_sha256=runner.branch.TABLE_SHA,
        entrypoints=runner.ARMS, videos=33, frames=3912, runtime_arms=2, decoder='cpu',
        plan_check_exit_code=0, zip_crc_and_member_hashes_valid=True, labels_included=False,
        runtime_sources_changed=False, local_same_sha_asset_copies=external_copies,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
            (Path(__file__), EXP/'code/run_final_pair.py', EXP/'code/final_pair_transport.py')},
        model_calls=0, training_runs=0, scoring_runs=0, network_calls=0)
    save(args.output/'receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
