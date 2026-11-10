"""Minimal nested-calibration job referencing the completed visual batch assets.

No videos, pretrained weights or stem cache are uploaded or extracted. Only
small new code/plan/provenance travel in the packet. Existing transport excludes
the thirty inner checkpoints from download while retaining their hashes.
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
EXP_REL = 'experiments/20261110_visual_calibration'
OLD_REL = 'experiments/20261110_adapted_visual_contact'
OLD_SERVER = '/mnt/storage/' + OLD_REL + '/server_batches/research_v001'
OLD_PACKET_REL = OLD_REL + '/runs/packet_v002/bundle'
COLLECTION_REL = OLD_REL + '/runs/server_full_runtime_v001/collection_20261110T071819061827Z/extracted/runs/research_v001'
API_CODE = ROOT / 'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle/code'
TRANSPORT_REL = 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
FIXED = dict(server_base='/mnt/storage/experiments/20261110_visual_calibration/server_batches/research_v001',
    timeout_seconds=0,
    verify_command=['python', '-B', 'code/calibration_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/calibration_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/research_v001'],
    status_paths=['runs/research_v001/batch_receipt.json', 'runs/research_v001/training/run_status.json'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


api = module('calibration_existing_batch_api', (CODE if (CODE / 'run_external130_batch.py').exists()
                                             else API_CODE) / 'run_external130_batch.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def inspect(bundle, workspace=None):
    api.verify_payload(bundle)
    contract = api.read(bundle / 'batch_contract.json')
    require(contract['schema'] == 'visual_calibration_batch.v1'
            and contract['server_base'] == FIXED['server_base']
            and contract['server_assets_root'] == OLD_SERVER + '/bundle/workspace'
            and contract['server_cache'] == OLD_SERVER + '/cache/stem_v001'
            and contract['training_timeout_seconds'] is None
            and contract['inner_checkpoints_returned'] is False,
            'Frozen batch boundary differs')
    api.exact(bundle / 'plan.json', contract['plan_sha256'])
    plan = api.read(bundle / 'plan.json')
    require(plan['schema'] == 'visual_calibration_nested_plan.v1', 'Unexpected nested plan')
    new_root = bundle / 'workspace' / EXP_REL
    require(plan['protocol_sha256'] == api.sha(new_root / 'protocol_v001.json')
            and plan['training_source_sha256'] == api.sha(new_root / 'code/train_nested_visual.py')
            and plan['preparation_source_sha256'] == api.sha(new_root / 'code/prepare_nested_plan.py'),
            'Plan was frozen against different protocol or training code')
    require(plan['expected'] == dict(visual_training_runs=30, calibration_fits=10, outer_models_reused=10,
            outer_heldout_videos=121, candidates=17559, epochs_per_visual_fit=16)
            and all(plan['data_scope'][k] is False for k in ('protected33_used', 'external130_used', 'public15_used')),
            'Nested training scope differs')
    protocol = api.read(new_root / 'protocol_v001.json')
    require(protocol['schema'] == 'nested_visual_calibration.v1'
            and protocol['nested_design']['new_visual_fits'] == 30
            and protocol['nested_design']['calibration_fits'] == 10
            and protocol['calibration']['bounds'] == [0, 1]
            and protocol['scope']['all_real_fitting_on_server'] is True,
            'Frozen protocol differs')
    for reference in contract['external_references']:
        if workspace is None:
            path = Path(reference['server_path'])
        elif reference['local_path'] is not None:
            path = api.contained(workspace, reference['local_path'])
        else:
            # The large cache was deliberately never downloaded. Its current
            # server hash is checked by deploy verification, not claimed here.
            require(reference['role'] == 'stem_cache', 'Unexpected unavailable local reference')
            continue
        api.exact(path, reference['sha256'], reference['bytes'])
    if workspace is not None:
        for name, info in contract['new_sources'].items():
            api.exact(api.contained(workspace, name), info['sha256'], info['bytes'])
    runtime = Path(workspace) / 'participant' if workspace else Path('/mnt/storage/participant')
    for name, digest in contract['official_check_sha256'].items():
        api.exact(api.contained(runtime, name), digest)
    stem = api.read(bundle / 'provenance/stem_receipt.json')
    old_status = api.read(bundle / 'provenance/outer_run_status.json')
    require(plan['cache_reference']['receipt_sha256'] == api.sha(bundle / 'provenance/stem_receipt.json')
            and plan['outer_reference']['run_status_sha256'] == api.sha(bundle / 'provenance/outer_run_status.json')
            and plan['outer_reference']['probabilities_sha256'] == contract['outer_predictions_sha256'],
            'Nested plan and prior runtime provenance differ')
    require(stem['complete'] and stem['rows'] == 17559 and stem['videos'] == 121
            and stem['dtype'] == 'float32' and old_status['completed']
            and old_status['training_runs'] == 10 and old_status['candidates'] == 17559
            and old_status['predictions_sha256'] == contract['outer_predictions_sha256'],
            'Prior extraction/training evidence is incomplete')
    return contract, plan


def prepare(packet, plan_path):
    require(packet.is_relative_to(EXP / 'runs') and not packet.exists(), 'Use a new packet directory')
    require(plan_path.is_relative_to(EXP / 'runs'), 'Plan must be in this experiment')
    old_bundle = ROOT / OLD_PACKET_REL
    old_contract = api.read(old_bundle / 'batch_contract.json')
    collection = ROOT / COLLECTION_REL
    stem_path = collection / 'extraction/receipt.json'
    old_status_path = collection / 'training/run_status.json'
    stem, old_status = api.read(stem_path), api.read(old_status_path)
    require(old_status['completed'] and old_status['training_runs'] == 10, 'Previous outer models incomplete')
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    refs = []
    for relative, info in old_contract['workspace_sources'].items():
        local = OLD_PACKET_REL + '/workspace/' + relative
        refs.append(dict(role='prior_asset', server_path=OLD_SERVER + '/bundle/workspace/' + relative,
                         local_path=local, **info))
    for name, info in stem['files'].items():
        local = None if name == 'stem_features.npy' else OLD_PACKET_REL + '/workspace/' + OLD_REL + '/runs/assets_v001/' + name
        refs.append(dict(role='stem_cache' if local is None else 'cache_metadata',
            server_path=OLD_SERVER + '/cache/stem_v001/' + name, local_path=local, **info))
    for role, local, server in (
        ('stem_receipt', stem_path, OLD_SERVER + '/cache/stem_v001/receipt.json'),
        ('outer_status', old_status_path, OLD_SERVER + '/runs/research_v001/training/run_status.json'),
        ('outer_probabilities', collection / 'training/probabilities_by_video.json',
             OLD_SERVER + '/runs/research_v001/training/probabilities_by_video.json')):
        refs.append(dict(role=role, local_path=local.relative_to(ROOT).as_posix(), server_path=server,
                         sha256=api.sha(local), bytes=local.stat().st_size))
    sources = {}
    new_files = [CODE / 'train_nested_visual.py', CODE / 'prepare_nested_plan.py', EXP / 'protocol_v001.json']
    for source in new_files:
        relative = source.relative_to(ROOT).as_posix()
        info = dict(sha256=api.sha(source), bytes=source.stat().st_size)
        sources[relative] = info
        copy(source, bundle / 'workspace' / relative)
    sources[plan_path.relative_to(ROOT).as_posix()] = dict(sha256=api.sha(plan_path), bytes=plan_path.stat().st_size)
    copy(plan_path, bundle / 'plan.json')
    copy(stem_path, bundle / 'provenance/stem_receipt.json')
    copy(old_status_path, bundle / 'provenance/outer_run_status.json')
    for source in (Path(__file__), API_CODE / 'run_external130_batch.py', API_CODE / 'public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    old_plan = api.read(old_bundle / 'workspace' / old_contract['assets_plan']['path'])
    contract = dict(schema='visual_calibration_batch.v1', server_base=FIXED['server_base'],
        plan_sha256=api.sha(plan_path), new_sources=sources, external_references=refs,
        server_assets_root=OLD_SERVER + '/bundle/workspace', server_cache=OLD_SERVER + '/cache/stem_v001',
        server_pretrained=OLD_SERVER + '/bundle/workspace/' + old_plan['pretrained']['path'],
        server_outer_probabilities=OLD_SERVER + '/runs/research_v001/training/probabilities_by_video.json',
        outer_predictions_sha256=old_status['predictions_sha256'],
        official_check_sha256=old_contract['official_check_sha256'], environment=old_contract['environment'],
        expected_visual_fits=30, expected_calibration_fits=10, reused_outer_models=10,
        expected_videos=121, expected_candidates=17559, training_timeout_seconds=None,
        inner_checkpoints_returned=False, stem_cache_returned=False, new_video_extraction=False,
        scope=dict(development121_only=True, former33_used=False, external130_used=False,
                   public15_used=False, deployment_fit=False, server_event_scoring=False))
    api.save(bundle / 'batch_contract.json', contract)
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False,
        labels_external='original development121 only', raw_media_included=False,
        weights_included=False, stem_cache_included=False, files=files))
    inspect(bundle, ROOT)
    archive = packet / 'visual_calibration_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(json.dumps(dict(packet=str(packet), bytes=archive.stat().st_size, sha256=api.sha(archive),
        members=len(files), remote_cache_verified=False, network_calls=0, model_runs=0, training_runs=0)), flush=True)


def execute(bundle, output):
    contract, plan = inspect(bundle)
    if output is None:
        print('Frozen nested plan and prior source/cache/probabilities verified; no model calls', flush=True)
        return
    require(sys.platform == 'linux', 'Training requires the GPU instance')
    base = bundle.parent
    require(str(base) == contract['server_base'] and output == base / 'runs/research_v001',
            'Use the sealed independent run directory')
    output.mkdir(parents=True, exist_ok=False)
    helper, started = api.helper_module(), time.perf_counter()
    env = api.environment_for(contract['environment'])
    official = Path('/mnt/storage/participant')
    receipt = dict(completed=False, exit_code=1, pid=os.getpid(), stage='preflight',
        started_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=contract['plan_sha256'],
        contract_sha256=api.sha(bundle / 'batch_contract.json'), preflight={},
        stem_cache_reused=contract['server_cache'], new_video_extraction=False,
        stem_cache_returned=False, inner_checkpoints_returned=False)
    api.save(output / 'batch_receipt.json', receipt)
    try:
        checks = [('gpu_inventory', ['nvidia-smi', '-L']),
            ('gpu_busy', ['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])]
        for task in ('pingpang', 'basketball'):
            for script, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                checks.append((task + '_' + Path(script).stem,
                    [sys.executable, '-B', str(official / task / script), *args]))
        checks.append(('calibration_dependencies', [sys.executable, '-B', '-c',
            "import json, scipy, torch, torchvision; print(json.dumps(dict(scipy=scipy.__version__, torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.cuda.is_available())))"]))
        for name, cmd in checks:
            log = output / (name + '.log')
            result = helper.command(cmd, log, 120, env, cwd=official)
            receipt['preflight'][name] = result
            api.save(output / 'batch_receipt.json', receipt)
            require(not result['exit_code'] and not result['stop_reason'], 'Preflight failed: ' + name)
            if name == 'gpu_busy':
                require(log.read_text().strip() in ('', 'No running processes found'), 'GPU0 is occupied')
        receipt['stage'] = 'training_nested_visual_and_calibration'
        api.save(output / 'batch_receipt.json', receipt)
        command = [sys.executable, '-u', '-B', str(bundle / 'workspace' / EXP_REL / 'code/train_nested_visual.py'),
            '--assets-root', contract['server_assets_root'], '--cache', contract['server_cache'],
            '--pretrained', contract['server_pretrained'], '--outer-probabilities', contract['server_outer_probabilities'],
            '--plan', str(bundle / 'plan.json'), '--output', str(output / 'training'), '--device', 'cuda:0', '--execute']
        result = helper.command(command, output / 'training.log', float('inf'), env,
                                resource_path=output / 'training_resources.jsonl', cwd=bundle / 'workspace')
        receipt['training_process'] = result
        require(not result['exit_code'] and not result['stop_reason'], 'Nested training did not complete')
        status = api.read(output / 'training/run_status.json')
        require(status['completed'] and status['exit_code'] == 0
                and status['visual_training_runs'] == 30 and status['calibration_fits'] == 10
                and status['outer_models_reused'] == 10 and status['outer_heldout_videos'] == 121
                and status['candidates'] == 17559
                and all(status[k] is False for k in ('protected33_used', 'external130_used', 'public15_used')),
                'Nested-fit completeness or data scope differs')
        api.exact(output / 'training/probabilities_by_video.json', status['predictions_sha256'])
        api.exact(output / 'training/raw_outer_probabilities_by_video.json', contract['outer_predictions_sha256'])
        require(status['raw_outer_predictions_sha256'] == contract['outer_predictions_sha256'],
                'Raw outer probabilities must be reused byte-for-byte')
        models = []
        for outer in range(10):
            folder = output / f'training/outer_{outer:02d}'
            require((folder / 'calibration.json').is_file(), 'Missing calibration fit')
            for inner in range(3):
                fit_dir = folder / f'inner_{inner:02d}'
                fit = api.read(fit_dir / 'fit_receipt.json')
                api.exact(fit_dir / 'model.pt', fit['model_sha256'])
                models.append(dict(path=(fit_dir / 'model.pt').relative_to(output).as_posix(),
                    sha256=fit['model_sha256'], bytes=(fit_dir / 'model.pt').stat().st_size))
        receipt['remote_only_models'] = models
        api.verify_payload(bundle)
        receipt['files'] = {p.relative_to(output).as_posix(): dict(sha256=api.sha(p), bytes=p.stat().st_size)
                            for p in sorted((output / 'training').rglob('*')) if p.is_file() and p.suffix != '.pt'}
        receipt.update(completed=True, exit_code=0, stage='complete', visual_training_runs=30,
                       calibration_fits=10, outer_models_reused=10)
    except BaseException:
        receipt.update(stage='failed', error=traceback.format_exc())
        raise
    finally:
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')


def verify_collected_retention(name):
    """Check the normal collection's exclusions; do not download checkpoints."""
    parent = EXP / 'runs' / ('server_' + name + '_v001')
    destination = max(p for p in parent.glob('collection_*') if p.is_dir())
    collection = api.read(next(destination.glob('collection_*.json')))
    result_root = destination / 'extracted/runs/research_v001'
    allowed = {f'runs/research_v001/training/outer_{o:02d}/inner_{i:02d}/model.pt'
               for o in range(10) for i in range(3)}
    models = {row['path']: row for row in collection['excluded'] if row['path'].endswith('/model.pt')}
    require(set(models) <= allowed and not list(result_root.rglob('*.pt')),
            'Checkpoint collection escaped the remote-only policy')
    batch = api.read(result_root / 'batch_receipt.json') if (result_root / 'batch_receipt.json').is_file() else dict(completed=False)
    if batch['completed']:
        require(set(models) == allowed, 'Completed batch did not retain all thirty inner checkpoints')
        for model in batch['remote_only_models']:
            row = models['runs/research_v001/' + model['path']]
            require(row['sha256'] == model['sha256'] and row['bytes'] == model['bytes'],
                    'Remote checkpoint differs from the completed batch receipt')
    record = dict(batch_completed=batch['completed'], checkpoints_retained_remote=len(models),
                  checkpoints_downloaded=0, stem_cache_downloaded=False,
                  model_references=list(models.values()))
    api.save(destination / 'remote_model_retention.json', record)
    print(json.dumps(dict(checkpoints_retained_remote=len(models), checkpoints_downloaded=0,
                         stem_cache_downloaded=False, batch_completed=batch['completed'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--plan', type=Path, default=EXP / 'runs/plan_v001/plan.json')
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        require(not remaining, 'Unexpected preparation arguments')
        prepare(args.prepare.resolve(), args.plan.resolve())
    elif args.bundle_root:
        require(not remaining, 'Unexpected bundle arguments')
        if args.local_workspace:
            require(args.output is None, 'Local verification cannot start training')
            inspect(args.bundle_root.resolve(), args.local_workspace.resolve())
            print('Local packet/references verified; remote-only stem identity remains for deploy check; no model/network calls', flush=True)
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        path = ROOT / TRANSPORT_REL
        api.exact(path, TRANSPORT_SHA)
        transport = module('calibration_existing_transport', path)
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        old_helper = transport.helper

        def helper():
            existing = old_helper()
            collect = existing.collect

            def collect_and_verify(client, name, cfg):
                collect(client, name, cfg)
                verify_collected_retention(name)

            existing.collect = collect_and_verify
            return existing

        transport.helper = helper
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
