"""Reuse the sealed 11/06 runtime; overlay only locally checked table CPU code."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PRIOR = ROOT / 'experiments/20261106_streaming_3d_restore/runs/packet_v001/bundle'
VERSION = EXP / 'versions/v001/participant'
PREFIX = 'version/participant/pingpang/participant/table_fast_v001/'
PRIOR_SHA = '8c8a28059f2225c020d9bdbae61190b53d40a732823f9e37eff2a639ecb83232'
PRIOR_PLAN_SHA = '81a72aac315660b2b6ee361bc06a111b56bb930a7fd0590fb80f27e53f021288'
HELPERS = ROOT / 'experiments/20261103_heads_runtime_and_3d/code'
HELPER_SHA = '237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6'
SERVER_BASE = '/mnt/storage/experiments/20261107_geometry_consistency_speed/server_batches/table_speed_v001'
sys.path.append(str(HELPERS))
from public_heads_batch import ENGINE_REL, ENGINE_SHA, sha, exact, save
from server_speed_batch import ARMS, SCOPES, TABLE_SHA, LIFTING_SHA, verify_assets, validate_protocol


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fixed_inputs():
    exact(PRIOR / 'PAYLOAD_MANIFEST.json', PRIOR_SHA)
    exact(PRIOR / 'data/full_runtime_plan.json', PRIOR_PLAN_SHA)
    exact(HELPERS / 'public_heads_batch.py', HELPER_SHA)
    inventory = read(PRIOR / 'PAYLOAD_MANIFEST.json')
    plan = read(PRIOR / 'data/full_runtime_plan.json')
    rows = {row['path']: row for row in inventory['files']}
    files = {}
    for name, row in rows.items():
        if (name.startswith('version/participant/') or name.startswith('inputs/')
                or name in {'data/public15_native_index.json', 'data/fixed10_cpu_native_index.json',
                            'data/development_videos.json', 'code/public_heads_batch.py'}):
            exact(PRIOR / name, row['sha256'])
            files[name] = PRIOR / name
    for row in inventory['external_assets']:
        source = ROOT / row['local_identity_source']
        exact(source, row['sha256'])
        if source.stat().st_size != row['bytes']:
            raise ValueError('Original external asset size changed: ' + row['path'])
    if plan['scopes'] != SCOPES or plan['engine']['sha256'] != ENGINE_SHA or plan['engine']['relative_cache_path'] != ENGINE_REL:
        raise ValueError('Fixed 11/06 scopes or cached detector engine changed')
    parent_protocol = PRIOR / 'data/protocol.json'
    exact(parent_protocol, plan['protocol_sha256'])
    protocol = read(parent_protocol)
    protocol.update(schema='table_speed_protocol.v1', date='2026-11-07', entries=ARMS,
        question='Can byte-equivalent normalization and unchanged small-window minimize reduce complete streaming-3D cost?')
    for item in protocol['server_batch']['scopes_in_order']:
        item['arms'] = list(ARMS)
    protocol['local_validation'] = ['Frozen table CPU checks plus 11/06 parent source identity; no model forward locally']
    protocol['decision'] = 'Pure implementation comparison. Preserve all original 11/06 event/3D rules; quantify every semantic difference without relaxing equality.'
    validate_protocol(protocol)
    return inventory, plan, files, parent_protocol, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/packet_v001')
    parser.add_argument('--checks', type=Path, default=EXP / 'analysis/speed_checks_v001.json')
    parser.add_argument('--plan-only', action='store_true', help='Prepare commands and parent identities only; do not seal or copy candidate source')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((EXP / 'runs').resolve()):
        raise ValueError('Output must remain inside this experiment runs directory')
    if output.exists():
        raise FileExistsError('Preserve previous preparation; choose a new output')
    inventory, previous, files, parent_protocol, protocol = fixed_inputs()
    execute = ['python', '-u', '-B', 'bundle/code/server_speed_batch.py', '--bundle-root', 'bundle',
               '--output', 'runs/table_speed_v001', '--execute']
    preview = dict(schema='table_speed_preparation_plan.v1', created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, scopes=SCOPES, model_runs=4, runs_per_arm_per_scope=1, training_runs=0,
        scoring_runs=0, GT_read=False, protected33_used=False, engine=previous['engine'],
        frozen_parent_payload_manifest_sha256=PRIOR_SHA, frozen_parent_plan_sha256=PRIOR_PLAN_SHA,
        parent_runtime_files=sum(name.startswith('version/participant/') for name in files),
        external_assets=inventory['external_assets'], server_base=SERVER_BASE, execute_command=execute,
        estimated_open_minutes=[15,20], estimate_only=True, server_connections=0, model_calls=0,
        candidate_sealed=False, requires_final_local_checks_before_packet=True,
        preserves_1106_3d_nomination_and_fusion=True, new_geometry_head_included=False)
    if args.plan_only:
        output.mkdir(parents=True)
        save(output / 'plan.json', preview)
        save(output / 'receipt.json', dict(completed=True, plan_only=True, packet_sealed=False,
            local_parent_and_external_sha_verified=True, server_connections=0, model_calls=0))
        print(json.dumps(dict(completed=True, plan_only=True, packet_sealed=False,
            parent_runtime_files=preview['parent_runtime_files'], external_assets=len(inventory['external_assets']),
            model_runs_planned=4, model_calls=0, server_connections=0)))
        return
    checks = args.checks.resolve()
    if not checks.is_relative_to((EXP / 'analysis').resolve()):
        raise ValueError('Local check summary must belong to this experiment analysis')
    check = read(checks)
    if check.get('passed') is not True:
        raise ValueError('Final local checks have not passed; do not seal candidate')
    candidate = VERSION / 'pingpang/participant/table_fast_v001'
    candidate_files = {PREFIX + p.relative_to(candidate).as_posix(): p for p in sorted(candidate.rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    expected = {name.removeprefix(PREFIX): sha(source) for name, source in candidate_files.items()}
    if 'solution.py' not in expected or expected != check['candidate_source_sha256']:
        raise ValueError('Final candidate source differs from completed local checks')
    if set(files) & set(candidate_files):
        raise ValueError('New candidate must not overwrite the frozen runtime')
    files.update(candidate_files)
    files.update({'code/server_speed_batch.py': EXP / 'code/server_speed_batch.py',
        'rules/AGENTS.md': ROOT / 'AGENTS.md', 'data/local_checks.json': checks,
        'data/frozen_parent_protocol.json': parent_protocol})
    output.mkdir(parents=True)
    bundle = output / 'bundle'
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
    save(bundle / 'data/protocol.json', protocol)
    parent_sources = {row['path']:row['sha256'] for row in inventory['files'] if row['path'].startswith('version/participant/')}
    save(bundle / 'data/frozen_parent_identity.json', dict(payload_manifest_sha256=PRIOR_SHA,
        full_runtime_plan_sha256=PRIOR_PLAN_SHA, protocol_sha256=sha(parent_protocol), runtime_source_sha256=parent_sources))
    plan = dict(schema='table_speed_dual_scope.v1', created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), scopes=SCOPES, scope_order=list(SCOPES),
        runs_per_arm_per_scope=1, head_assets=previous['head_assets'],
        public_assets=dict(table=TABLE_SHA,lifting=LIFTING_SHA), engine=previous['engine'],
        per_arm_seconds=600, launcher_seconds=1800, estimated_open_minutes=[15,20],
        estimate_basis='Four fixed complete runs plus original preflight, transfer, hashes and collection; estimate only',
        model_runs=4, training_runs=0, scoring_runs=0, GT_read=False, protected33_used=False,
        protocol_sha256=sha(bundle / 'data/protocol.json'), local_checks_sha256=sha(checks),
        candidate_source_sha256={name:sha(source) for name,source in candidate_files.items()},
        frozen_parent_payload_manifest_sha256=PRIOR_SHA, frozen_parent_plan_sha256=PRIOR_PLAN_SHA,
        media_reused_remotely=True, automatic_scope_expansion=False,
        preserves_1106_3d_nomination_and_fusion=True, new_geometry_head_included=False,
        decoder_note='Public15 official GPU and fixed10 official CPU remain separate; no retry/recoding/resampling',
        timing=dict(primary='Official inference FPS, prepare/infer/total and child wall per scope',
            stages='Existing complete table/registration/lifting/decision receipts',
            resources='Same torch2/interop1/OpenCV1 prelude; bounded16 registration; process RSS and GPU samples',
            comparison='One fixed-order pair per decoder, not a repeatability or hidden-score estimate'),
        comparison=dict(exact_semantics_required=True,numeric_tolerance=0,
            fields='Final frame/XY, 2D outputs, candidates, reference/masks, geometry and 3D decisions; numerical deltas recorded',
            exclusions='Named elapsed times, implementation labels and independently bounded scheduling metrics',
            differences='Retain complete evidence; no tolerance relaxation, algorithm adjustment, scoring or rerun'),
        failure='Stop process/asset/lifecycle failure and preserve evidence; no automatic retry')
    save(bundle / 'data/full_runtime_plan.json',plan)
    rows=[dict(path=p.relative_to(bundle).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(bundle.rglob('*')) if p.is_file()]
    external=[dict(row,current_server_exists_verified=False) for row in inventory['external_assets']]
    save(bundle / 'PAYLOAD_MANIFEST.json',dict(schema='table_speed_packet.v1',files=rows,external_assets=external,
        labels_included=False,public_videos=15,development_videos=10,protected33_used=False,
        parent_source_snapshot='20261106_streaming_3d_restore packet_v001'))
    verify_assets(bundle,allow_missing_external=True)
    result=subprocess.run([sys.executable,'-B',str(bundle / 'code/server_speed_batch.py'),'--bundle-root',str(bundle),
        '--output',str(output / 'plan_only')],capture_output=True,text=True,encoding='utf-8')
    (output / 'plan_only.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Local bundle plan-only failed; preserve outputs')
    archive=output / 'table_speed_dual_scope_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as target:
        for row in rows:
            target.write(bundle / row['path'],row['path'])
        target.write(bundle / 'PAYLOAD_MANIFEST.json','PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None or set(stream.namelist()) != {r['path'] for r in rows}|{'PAYLOAD_MANIFEST.json'}:
            raise ValueError('ZIP CRC/inventory mismatch')
        for row in rows:
            if hashlib.sha256(stream.read(row['path'])).hexdigest()!=row['sha256']:
                raise ValueError('ZIP member differs')
    receipt=dict(completed=True,packet_sealed=True,archive=str(archive),archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),payload_manifest_sha256=sha(bundle / 'PAYLOAD_MANIFEST.json'),
        plan_sha256=sha(bundle / 'data/full_runtime_plan.json'),files=len(rows),external_assets=len(external),
        server_base=SERVER_BASE,execute_command=execute,local_plan_only_exit_code=0,
        server_connections=0,model_calls=0,training_runs=0,scoring_runs=0,candidate_source_sha256=expected,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
            (Path(__file__),EXP/'code/server_speed_batch.py',EXP/'code/speed_transport.py',HELPERS/'public_heads_batch.py')},
        external_server_presence='Unverified this round; verify original paths and SHA after authorized startup')
    save(output / 'receipt.json',receipt)
    save(EXP / 'analysis' / ('packet_preparation_'+output.name+'.json'),receipt)
    save(output / 'job.json',dict(server_base=SERVER_BASE,archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        verify_command=['python','-B','code/server_speed_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=execute,status_paths=['runs/table_speed_v001/batch_receipt.json'],timeout_seconds=1800))
    print(json.dumps({k:receipt[k] for k in ('completed','archive_bytes','archive_sha256','files','external_assets',
        'local_plan_only_exit_code','server_connections','model_calls')}))


if __name__=='__main__':
    main()
