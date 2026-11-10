"""Seal and run the development121 stem-extraction/ten-fold visual research batch.

Local preparation and --check never connect to the server. The unchanged
transport handles persistent launch/collect; the large stem cache stays outside
runs/. A narrow existing-style checkpoint collector retrieves only sealed folds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
EXP_REL = 'experiments/20261110_adapted_visual_contact'
API_CODE = ROOT / 'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle/code'
TRANSPORT_REL = 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
LOSS_REL = 'experiments/20261105_coverage_aware_events/code/train_dense_context.py'
LOCAL_MEDIA = 'experiments/20261102_research_foundation/cache/native121'
WEIGHTS_SHA = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
FIXED = dict(server_base='/mnt/storage/experiments/20261110_adapted_visual_contact/server_batches/research_v001',
    timeout_seconds=0,
    verify_command=['python', '-B', 'code/visual_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/visual_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/research_v001'],
    status_paths=['runs/research_v001/batch_receipt.json', 'runs/research_v001/training/run_status.json'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


# Same API and subprocess monitor used by final154_packet; no model imports.
api = module('visual_existing_batch_api', (CODE if (CODE / 'run_external130_batch.py').exists()
                                         else API_CODE) / 'run_external130_batch.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def verify_payload(bundle):
    # The prior helper explicitly rejects labels. This authorized training
    # packet uses the same hash/inventory checks with development labels named.
    manifest = api.read(bundle / 'PAYLOAD_MANIFEST.json')
    rows = manifest['files']
    names = [r['path'] for r in rows]
    require(manifest['labels_included'] is True and manifest['label_scope'] == 'original development121 only'
            and len(names) == len(set(names)), 'Unexpected training payload scope/inventory')
    for row in rows:
        api.exact(api.contained(bundle, row['path']), row['sha256'], row['bytes'])
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()}
    require(actual == set(names) | {'PAYLOAD_MANIFEST.json'}, 'Payload has missing/extra files')


def inspect(bundle, workspace=None):
    verify_payload(bundle)
    contract = api.read(bundle / 'batch_contract.json')
    require(contract['schema'] == 'adapted_visual_batch.v1' and contract['server_base'] == FIXED['server_base']
            and contract['cache_relative'] == 'cache/stem_v001'
            and contract['stem_timeout_seconds'] is None and contract['training_timeout_seconds'] is None,
            'Batch execution contract differs')
    assets = bundle / 'workspace'
    plan_path = api.contained(assets, contract['assets_plan']['path'])
    api.exact(plan_path, contract['assets_plan']['sha256'])
    plan = api.read(plan_path)
    require(plan['schema'] == 'adapted_visual_assets.v1'
            and plan['counts']['videos'] == 121 and plan['counts']['rows'] == 17559
            and plan['counts']['source_folds'] == 10 and plan['encoder']['dtype'] == 'float32'
            and plan['encoder']['output_shape'] == [17559, 3, 2, 96, 3, 3]
            and plan['pretrained']['sha256'] == WEIGHTS_SHA,
            'Frozen extraction scope or model differs')
    protocol = api.read(bundle / 'protocol_v001.json')
    require(protocol['schema'] == 'adapted_visual_contact_protocol.v1'
            and protocol['development']['videos'] == 121 and protocol['training']['fits'] == 10
            and protocol['training']['epochs'] == 16
            and protocol['model']['pretrained_sha256'] == WEIGHTS_SHA,
            'Fixed protocol differs')
    api.exact(api.contained(assets, plan['pretrained']['path']), WEIGHTS_SHA, plan['pretrained']['bytes'])
    require(contract['pretrained_in_payload'] is True, 'Pretrained must be bundled, not repaired remotely')
    if workspace is not None:
        for name, info in contract['workspace_sources'].items():
            api.exact(api.contained(workspace, name), info['sha256'], info['bytes'])
    runtime = Path(workspace) / 'participant' if workspace else Path('/mnt/storage/participant')
    for name, digest in contract['official_check_sha256'].items():
        api.exact(api.contained(runtime, name), digest)
    allow = api.read(api.contained(assets, plan['files']['allowlist']['path']))
    native = api.read(api.contained(assets, plan['files']['native_index']['path']))
    clips = native['clips']
    require(allow['role'] == 'development' and len(allow['video_ids']) == 121
            and {v['clip_id'] for v in clips} == set(allow['video_ids']), 'Media scope differs')
    media_root = Path(workspace) / LOCAL_MEDIA if workspace else Path(plan['server_video_root'])
    for video in clips:
        api.exact(api.contained(media_root, video['path']), video['media_sha256'])
    folds = api.read(api.contained(assets, plan['supervised_files']['folds.json']['path']))['folds']
    require([f['fold_id'] for f in folds] == list(range(10)), 'Unexpected fixed fold order')
    return contract, plan


def prepare(packet, assets_dir):
    require(packet.is_relative_to(EXP / 'runs') and not packet.exists(), 'Use a new packet directory')
    require(assets_dir.is_relative_to(EXP / 'runs'), 'Assets must be in this experiment')
    receipt = api.read(assets_dir / 'run_status.json')
    plan_path = assets_dir / 'plan.json'
    api.exact(plan_path, receipt['plan']['sha256'], receipt['plan']['bytes'])
    plan = api.read(plan_path)
    require(receipt['complete'] is True, 'Asset preparation is incomplete')
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    sources = {}
    items = list(receipt['payload_files']) + [receipt['plan'], plan['pretrained']]
    for relative in (EXP_REL + '/code/train_adapted_visual.py', LOSS_REL, EXP_REL + '/protocol_v001.json'):
        path = ROOT / relative
        items.append(dict(path=relative, sha256=api.sha(path), bytes=path.stat().st_size))
    for item in items:
        source = api.contained(ROOT, item['path'])
        api.exact(source, item['sha256'], item['bytes'])
        info = dict(sha256=item['sha256'], bytes=item['bytes'])
        require(item['path'] not in sources or sources[item['path']] == info, 'Conflicting duplicate source')
        sources[item['path']] = info
        copy(source, api.contained(bundle / 'workspace', item['path']))
    for source in (Path(__file__), API_CODE / 'run_external130_batch.py', API_CODE / 'public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    copy(EXP / 'protocol_v001.json', bundle / 'protocol_v001.json')
    check_files = [task + '/' + file for task in ('pingpang', 'basketball')
                   for file in ('integrity.py', '.integrity.json', 'scripts/check_env.py')]
    contract = dict(schema='adapted_visual_batch.v1', assets_plan=receipt['plan'], workspace_sources=sources,
        server_base=FIXED['server_base'], cache_relative='cache/stem_v001',
        stem_timeout_seconds=None, training_timeout_seconds=None, pretrained_in_payload=True,
        official_check_sha256={name: api.sha(ROOT / 'participant' / name) for name in check_files},
        environment=dict(clear_environment_exact=['SOLUTION', 'DECODER', 'PYTHONPATH', 'CUDA_VISIBLE_DEVICES'],
            clear_environment_prefixes=['PINGPANG_'], environment_set=dict(CUDA_VISIBLE_DEVICES='0',
                PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')),
        collection=dict(cache_returned=False, pretrained_returned=False,
            checkpoints=[f'runs/research_v001/training/fold_{i:02d}/model.pt' for i in range(10)],
            checkpoint_max_bytes=10000000, expected_fits=10),
        scope=dict(development121_only=True, former33_used=False, external130_used=False,
                   public15_used=False, deployment_fit=False, event_scoring=False))
    api.save(bundle / 'batch_contract.json', contract)
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=True,
        label_scope='original development121 only', raw_media_included=False, stem_cache_included=False, files=files))
    inspect(bundle, ROOT)
    archive = packet / 'adapted_visual_research_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(json.dumps(dict(packet=str(packet), bytes=archive.stat().st_size, sha256=api.sha(archive),
        members=len(files), uncompressed_bytes=sum(f['bytes'] for f in files),
        network_calls=0, model_runs=0, training_runs=0)), flush=True)


def copy_cache_receipts(cache, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('receipt.json', 'run_status.json'):
        source = cache / name
        if source.is_file():
            copy(source, destination / name)


def execute(bundle, output):
    contract, plan = inspect(bundle)
    if output is None:
        print('Frozen121 training packet, bundled pretrained and external media verified; no GPU/model calls', flush=True)
        return
    require(sys.platform == 'linux', 'Real extraction/training requires the GPU instance')
    base = bundle.parent
    require(str(base) == contract['server_base'] and output == base / 'runs/research_v001',
            'Execution output must use the sealed independent server batch')
    cache = api.contained(base, contract['cache_relative'])
    require(not cache.is_relative_to(base / 'runs') and not cache.exists(), 'Use a new remote-only cache')
    output.mkdir(parents=True, exist_ok=False)
    helper, start = api.helper_module(), time.perf_counter()
    env = api.environment_for(contract['environment'])
    assets, official = bundle / 'workspace', Path('/mnt/storage/participant')
    pretrained = api.contained(assets, plan['pretrained']['path'])
    receipt = dict(completed=False, exit_code=1, pid=os.getpid(), stage='preflight',
        started_utc=datetime.now(timezone.utc).isoformat(), assets_plan_sha256=contract['assets_plan']['sha256'],
        contract_sha256=api.sha(bundle / 'batch_contract.json'), pretrained_sha256=WEIGHTS_SHA,
        cache_path=str(cache), cache_returned=False, preflight={}, processes={})
    api.save(output / 'batch_receipt.json', receipt)
    try:
        checks = [('gpu_inventory', ['nvidia-smi', '-L']),
            ('gpu_busy', ['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])]
        for task in ('pingpang', 'basketball'):
            for script, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                checks.append((task + '_' + Path(script).stem,
                    [sys.executable, '-B', str(official / task / script), *args]))
        for name, cmd in checks:
            log = output / (name + '.log')
            result = helper.command(cmd, log, 120, env, cwd=official)
            receipt['preflight'][name] = result
            api.save(output / 'batch_receipt.json', receipt)
            require(not result['exit_code'] and not result['stop_reason'], 'Preflight failed: ' + name)
            if name == 'gpu_busy':
                require(log.read_text().strip() in ('', 'No running processes found'), 'GPU0 is occupied')
        receipt['stage'] = 'extracting_stem'
        api.save(output / 'batch_receipt.json', receipt)
        extract_cmd = [sys.executable, '-u', '-B', str(assets / EXP_REL / 'code/extract_stem_features.py'),
            '--assets-root', str(assets), '--plan', str(assets / contract['assets_plan']['path']),
            '--expected-plan-sha256', contract['assets_plan']['sha256'], '--video-root', plan['server_video_root'],
            '--weights', str(pretrained), '--output', str(cache), '--device', 'cuda:0', '--batch-size', '128', '--execute']
        result = helper.command(extract_cmd, output / 'extraction.log', float('inf'), env,
                                resource_path=output / 'extraction_resources.jsonl', cwd=assets)
        receipt['processes']['extraction'] = result
        copy_cache_receipts(cache, output / 'extraction')
        require(not result['exit_code'] and not result['stop_reason'], 'Stem extraction did not complete')
        extraction = api.read(cache / 'receipt.json')
        require(extraction['complete'] and extraction['rows'] == 17559 and extraction['videos'] == 121
                and extraction['pretrained_sha256'] == WEIGHTS_SHA
                and extraction['plan_sha256'] == contract['assets_plan']['sha256'], 'Invalid stem completion receipt')
        receipt['stage'] = 'training_ten_folds'
        api.save(output / 'batch_receipt.json', receipt)
        train_cmd = [sys.executable, '-u', '-B', str(assets / EXP_REL / 'code/train_adapted_visual.py'),
            '--assets-root', str(assets), '--cache', str(cache), '--pretrained', str(pretrained),
            '--output', str(output / 'training'), '--device', 'cuda:0', '--execute']
        result = helper.command(train_cmd, output / 'training.log', float('inf'), env,
                                resource_path=output / 'training_resources.jsonl', cwd=assets)
        receipt['processes']['training'] = result
        require(not result['exit_code'] and not result['stop_reason'], 'Ten-fold training did not complete')
        status = api.read(output / 'training/run_status.json')
        require(status['completed'] and status['exit_code'] == 0 and status['training_runs'] == 10
                and status['training_runs_started'] == 10 and status['candidates'] == 17559
                and status['training']['epochs'] == 16 and status['deployment_fit'] is False
                and all(status[k] is False for k in ('protected33_used', 'external130_used', 'public15_used')),
                'Training scope/completeness differs')
        api.exact(output / 'training/probabilities_by_video.json', status['predictions_sha256'])
        require([f['fold'] for f in status['folds']] == list(range(10)), 'Unexpected completed fold set')
        for fold in status['folds']:
            folder = output / f'training/fold_{fold["fold"]:02d}'
            fit = api.read(folder / 'fit_receipt.json')
            require(fit == fold and fit['pretrained_bn_unchanged'], 'Fold receipt differs')
            api.exact(folder / 'model.pt', fit['model_sha256'])
        verify_payload(bundle)
        receipt['files'] = {p.relative_to(output).as_posix(): dict(sha256=api.sha(p), bytes=p.stat().st_size)
                            for folder in ('training', 'extraction')
                            for p in sorted((output / folder).rglob('*')) if p.is_file()}
        receipt.update(completed=True, exit_code=0, stage='complete', training_runs=10)
    except BaseException:
        receipt.update(stage='failed', error=traceback.format_exc())
        raise
    finally:
        copy_cache_receipts(cache, output / 'extraction')
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')


def fetch_checkpoints(transport, client, name, cfg):
    """Reuse the final154 table-checkpoint pattern, bounded to completed folds."""
    parent = EXP / 'runs' / ('server_' + name + '_v001')
    destination = max(p for p in parent.glob('collection_*') if p.is_dir())
    collection = api.read(next(destination.glob('collection_*.json')))
    training = destination / 'extracted/runs/research_v001/training'
    if not (training / 'run_status.json').is_file():
        return
    status = api.read(training / 'run_status.json')
    # Preserve any completed earlier folds even if a later fold exceeded its
    # budget. Never label an incomplete ten-fold batch as completed.
    completed = []
    for number in range(10):
        folder = training / f'fold_{number:02d}'
        if not (folder / 'fit_receipt.json').is_file():
            continue
        fit = api.read(folder / 'fit_receipt.json')
        require(fit['fold'] == number and fit['pretrained_bn_unchanged'], 'Invalid completed fold identity')
        relative = f'runs/research_v001/training/fold_{number:02d}/model.pt'
        rows = [r for r in collection['excluded'] if r['path'] == relative]
        require(len(rows) == 1, 'Expected exactly one excluded checkpoint for a completed fold')
        row = rows[0]
        require(row['sha256'] == fit['model_sha256'] and 0 < row['bytes'] < 10000000,
                'Checkpoint identity or bounded size differs')
        target = destination / 'extracted' / relative
        partial = target.with_suffix('.pt.partial')
        require(not target.exists() and not partial.exists(), 'Checkpoint destination already exists')
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(120)
            sftp.get(cfg['server_base'] + '/' + relative, str(partial))
        api.exact(partial, row['sha256'], row['bytes'])
        partial.rename(target)
        completed.append(dict(path=relative, sha256=row['sha256'], bytes=row['bytes']))
    if status['completed']:
        require(len(completed) == 10 and status['training_runs'] == 10, 'Missing completed fold checkpoints')
    record = dict(checkpoints=completed, model_count=len(completed), cache_returned=False,
                  batch_completed=status['completed'], launcher_exit_code=collection['launcher_exit_code'])
    api.save(destination / 'model_collection.json', record)
    print(json.dumps(record), flush=True)


def transport_main(remaining):
    path = ROOT / TRANSPORT_REL
    api.exact(path, TRANSPORT_SHA)
    previous = module('visual_existing_transport', path)
    previous.EXP, previous.ROOT, previous.FIXED = EXP, ROOT, FIXED
    old_helper = previous.helper

    def helper():
        transport = old_helper()
        collect_evidence = transport.collect

        def collect(client, name, cfg):
            collect_evidence(client, name, cfg)
            fetch_checkpoints(transport, client, name, cfg)

        transport.collect = collect
        return transport

    previous.helper = helper
    sys.argv = [sys.argv[0], *remaining]
    previous.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--assets-dir', type=Path, default=EXP / 'runs/assets_v001')
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        require(not remaining, 'Unexpected prepare arguments')
        prepare(args.prepare.resolve(), args.assets_dir.resolve())
    elif args.bundle_root:
        require(not remaining, 'Unexpected bundle arguments')
        if args.local_workspace:
            require(args.output is None, 'Local verification cannot start training')
            inspect(args.bundle_root.resolve(), args.local_workspace.resolve())
            print('Local training packet, sources and121 media verified; no model/network calls', flush=True)
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        transport_main(remaining)


if __name__ == '__main__':
    main()
