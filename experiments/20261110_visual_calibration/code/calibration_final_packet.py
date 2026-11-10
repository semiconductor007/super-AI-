"""Frozen final154 visual fit,121-OOF scalar fit and four independent video runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
REL = 'experiments/20261110_visual_calibration'
FINAL_REL = 'experiments/20261109_final154_refit'
BASE_LOCAL = ROOT / FINAL_REL / 'runs/evaluation_packet_v002/bundle'
BASE_REMOTE = '/mnt/storage/' + FINAL_REL + '/server_batches/evaluation_v001/bundle'
OLD_WORKSPACE = '/mnt/storage/experiments/20261110_adapted_visual_contact/server_batches/research_v001/bundle/workspace'
OLD_CACHE = '/mnt/storage/experiments/20261110_adapted_visual_contact/server_batches/research_v001/cache/stem_v001'
MEDIA33_LOCAL = 'experiments/20261107_confirmation33_fixed_comparison/runs/data_v001/input/native33'
MEDIA33_REMOTE = '/mnt/storage/experiments/20261107_confirmation33_fixed_comparison/server_batches/fixed33_v001/bundle/input/native33'
TRANSPORT_REL = 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
MODEL_DEST = 'pingpang/participant/weights/visual_calibration_v001/model.pt'
CALIBRATION_DEST = 'pingpang/participant/weights/visual_calibration_v001/calibration.json'
ENTRIES = dict(BASE154='participant.table_guard_v001.channel_solution:Solution',
               CALIBRATED154='participant.visual_calibration_v001.solution:Solution')
FIXED = dict(server_base='/mnt/storage/experiments/20261110_visual_calibration/server_batches/final154_v001',
    timeout_seconds=0,
    verify_command=['python', '-B', 'code/calibration_final_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/calibration_final_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/final_v001'],
    status_paths=['runs/final_v001/batch_receipt.json', 'runs/final_v001/training/run_status.json'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


f = module('calibration_final_existing_batch', CODE / 'final154_packet.py' if (CODE / 'final154_packet.py').exists()
           else ROOT / FINAL_REL / 'code/final154_packet.py')
api, require = f.api, f.require


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def verify_payload(bundle):
    manifest = api.read(bundle / 'PAYLOAD_MANIFEST.json')
    rows = manifest['files']
    names = [r['path'] for r in rows]
    require(manifest['labels_included'] is True and manifest['label_scope'] == 'authorized final154 only'
            and len(set(names)) == len(names), 'Unexpected final training payload')
    for row in rows:
        api.exact(api.contained(bundle, row['path']), row['sha256'], row['bytes'])
    require({p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()}
            == set(names) | {'PAYLOAD_MANIFEST.json'}, 'Payload contains missing/extra files')


def inspect(bundle, workspace=None):
    verify_payload(bundle)
    contract = api.read(bundle / 'final_batch_contract.json')
    require(contract['schema'] == 'visual_calibration_final_batch.v1' and contract['entries'] == ENTRIES
            and contract['server_base'] == FIXED['server_base'] and contract['training_timeout_seconds'] is None,
            'Final batch identity differs')
    plan_path = bundle / 'training_plan/plan.json'
    api.exact(plan_path, contract['plan_sha256'])
    plan = api.read(plan_path)
    require(plan['schema'] == 'final154_visual_plan.v1' and plan['counts']['rows'] == 20641
            and plan['counts']['base121_rows'] == 17559 and plan['counts']['additional33_rows'] == 3082,
            'Final training scope differs')
    for info in plan['inputs'].values():
        api.exact(api.contained(plan_path.parent, info['name']), info['sha256'], info['bytes'])
    protocol = api.read(bundle / 'workspace' / REL / 'final_protocol_v001.json')
    require(protocol['schema'] == 'visual_calibration_final154.v1'
            and protocol['evaluation']['arms'] == list(ENTRIES)
            and protocol['evaluation']['runs'] == 4 and protocol['visual_training']['epochs'] == 16
            and protocol['runtime']['forward_candidate_batch_size'] == 32,
            'Final protocol differs')
    for row in contract['external_references']:
        if workspace is None:
            path = Path(row['server_path'])
        elif row['local_path'] is not None:
            path = api.contained(workspace, row['local_path'])
        else:
            require(row['role'] == 'stem_cache', 'Unexpected remote-only asset')
            continue
        api.exact(path, row['sha256'], row['bytes'])
    if workspace is not None:
        for relative, info in contract['new_sources'].items():
            api.exact(api.contained(workspace, relative), info['sha256'], info['bytes'])
    requests = api.read(bundle / 'training_plan/additional33_requests.json')
    require(requests['schema'] == 'final154_additional33_requests.v1' and len(requests['clips']) == 33,
            'Only the former33 media may be decoded')
    media = Path(workspace) / MEDIA33_LOCAL if workspace else Path(MEDIA33_REMOTE)
    for clip in requests['clips']:
        api.exact(api.contained(media, clip['path']), clip['media_sha256'])
    baseline = Path(workspace) / FINAL_REL / 'runs/evaluation_packet_v002/bundle' if workspace else Path(BASE_REMOTE)
    api.exact(baseline / 'PAYLOAD_MANIFEST.json', contract['baseline_manifest_sha256'])
    base, engine, final_plan, scopes = f.inspect(baseline, workspace)
    require(final_plan['chain'] == 'CHANNEL_TABLE' and final_plan['weight_sha256'] == contract['base_weight_sha256'],
            'Fixed original154 baseline differs')
    return contract, plan, baseline, base, engine, final_plan, scopes


def prepare(packet, plan_dir):
    require(packet.is_relative_to(EXP / 'runs') and not packet.exists(), 'Use a new final packet directory')
    plan_path = plan_dir / 'plan.json'
    plan = api.read(plan_path)
    previous = api.read(EXP / 'runs/packet_v001/bundle/batch_contract.json')
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    sources = {}

    def add(source, destination):
        relative = source.relative_to(ROOT).as_posix()
        sources[relative] = dict(sha256=api.sha(source), bytes=source.stat().st_size)
        copy(source, destination)

    for source in [plan_path, *[api.contained(plan_dir, info['name']) for info in plan['inputs'].values()]]:
        add(source, bundle / 'training_plan' / source.name)
    for name in ('extract_final_stem.py', 'train_final_visual.py', 'prepare_final_plan.py',
                 'train_nested_visual.py', 'prepare_nested_plan.py'):
        add(CODE / name, bundle / 'workspace' / REL / 'code' / name)
    for name in ('protocol_v001.json', 'final_protocol_v001.json'):
        add(EXP / name, bundle / 'workspace' / REL / name)
    # The candidate's native modules are the only new inference overlay.
    overlay = EXP / 'versions/v001/participant'
    for source in sorted(overlay.rglob('*.py')):
        add(source, bundle / 'candidate_overlay' / source.relative_to(overlay))
    for source in (Path(__file__), ROOT / FINAL_REL / 'code/final154_packet.py',
                   ROOT / 'experiments/20261109_deadline_visual_release/code/run_deadline_public.py',
                   BASE_LOCAL / 'code/run_external130_batch.py', BASE_LOCAL / 'code/public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    final_plan = api.read(BASE_LOCAL / 'final_plan.json')
    contract = dict(schema='visual_calibration_final_batch.v1', server_base=FIXED['server_base'],
        entries=ENTRIES, new_sources=sources, external_references=previous['external_references'],
        plan_sha256=api.sha(plan_path), baseline_manifest_sha256=api.sha(BASE_LOCAL/'PAYLOAD_MANIFEST.json'),
        base_weight_sha256=final_plan['weight_sha256'],
        server_assets_root=previous['server_assets_root'], server_base_cache=previous['server_cache'],
        server_pretrained=previous['server_pretrained'],
        server_outer_probabilities=previous['server_outer_probabilities'],
        outer_predictions_sha256=previous['outer_predictions_sha256'],
        environment=previous['environment'], official_check_sha256=previous['official_check_sha256'],
        training_timeout_seconds=None, new_visual_fits=1, calibration_fits=1,
        visual_training_videos=154, calibration_videos=121, target_inference_fps=55,
        cache_relative='cache/final154_stem_v001', checkpoint_relative='runs/final_v001/training/visual/model.pt',
        source_model_destination=MODEL_DEST, scalar_destination=CALIBRATION_DEST,
        default_entrypoint_modified=False, captain_deployment_modified=False)
    api.save(bundle / 'final_batch_contract.json', contract)
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=True,
        label_scope='authorized final154 only', files=files, raw_media_included=False, stem_cache_included=False))
    inspect(bundle, ROOT)
    archive = packet / 'calibrated_visual_final154_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(json.dumps(dict(packet=str(packet), bytes=archive.stat().st_size, sha256=api.sha(archive),
        members=len(files), remote_cache_verified=False, network_calls=0, training_runs=0)), flush=True)


def copy_extraction_receipts(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ('receipt.json', 'run_status.json', 'exit_code.txt'):
        if (cache/name).is_file():
            copy(cache/name, output/name)


def execute(bundle, output):
    contract, plan, baseline, base_arm, engine, base_plan, scopes = inspect(bundle)
    if output is None:
        print('Final154 plan, former33 media, prior121 cache references and fixed comparison assets verified; no models run', flush=True)
        return
    require(sys.platform == 'linux' and str(bundle.parent) == FIXED['server_base']
            and output == bundle.parent/'runs/final_v001', 'Use the frozen independent server run')
    cache = api.contained(bundle.parent, contract['cache_relative'])
    require(not cache.exists(), 'Do not replace an existing final stem cache')
    output.mkdir(parents=True, exist_ok=False)
    helper, started = api.helper_module(), time.perf_counter()
    env = api.environment_for(contract['environment'])
    official = Path('/mnt/storage/participant')
    receipt = dict(completed=False, exit_code=1, stage='preflight', pid=os.getpid(), arms={},
        engine_sha256=engine['sha256'], started_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=contract['plan_sha256'], preflight={}, processes={})
    api.save(output/'batch_receipt.json', receipt)
    try:
        checks = [('gpu_inventory', ['nvidia-smi', '-L']),
            ('gpu_busy', ['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])]
        for task in ('pingpang', 'basketball'):
            for script, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                checks.append((task+'_'+Path(script).stem, [sys.executable, '-B', str(official/task/script), *args]))
        checks.append(('training_dependencies', [sys.executable, '-B', '-c',
            "import json,scipy,torch,torchvision,av; print(json.dumps(dict(scipy=scipy.__version__,torch=torch.__version__,torchvision=torchvision.__version__,av=av.__version__)))"]))
        for name, command in checks:
            log = output/(name+'.log')
            result = helper.command(command, log, 120, env, cwd=official)
            receipt['preflight'][name] = result
            api.save(output/'batch_receipt.json', receipt)
            require(not result['exit_code'] and not result['stop_reason'], 'Preflight failed: '+name)
            if name == 'gpu_busy':
                require(log.read_text().strip() in ('', 'No running processes found'), 'GPU0 is occupied')
        work = bundle/'workspace'
        receipt['stage'] = 'extract_additional33'
        api.save(output/'batch_receipt.json', receipt)
        command = [sys.executable, '-u', '-B', str(work/REL/'code/extract_final_stem.py'),
            '--assets-root', contract['server_assets_root'], '--base-cache', contract['server_base_cache'],
            '--weights', contract['server_pretrained'], '--plan', str(bundle/'training_plan/plan.json'),
            '--output', str(cache), '--video-root', MEDIA33_REMOTE, '--device', 'cuda:0', '--execute']
        result = helper.command(command, output/'extraction.log', float('inf'), env,
                                resource_path=output/'extraction_resources.jsonl', cwd=work)
        receipt['processes']['extraction'] = result
        copy_extraction_receipts(cache, output/'extraction')
        require(not result['exit_code'] and not result['stop_reason'], 'Additional33 extraction failed')
        extraction = api.read(cache/'receipt.json')
        require(extraction['completed'] and extraction['rows'] == 20641 and extraction['prefix121_exact']
                and extraction['decoded_videos'] == 33, 'Final stem completeness differs')
        receipt['stage'] = 'fit_final_visual_and_scalar'
        api.save(output/'batch_receipt.json', receipt)
        command = [sys.executable, '-u', '-B', str(work/REL/'code/train_final_visual.py'),
            '--assets-root', contract['server_assets_root'], '--cache', str(cache),
            '--pretrained', contract['server_pretrained'], '--outer-probabilities', contract['server_outer_probabilities'],
            '--plan', str(bundle/'training_plan/plan.json'), '--output', str(output/'training'), '--device', 'cuda:0', '--execute']
        result = helper.command(command, output/'training.log', float('inf'), env,
                                resource_path=output/'training_resources.jsonl', cwd=work)
        receipt['processes']['training'] = result
        require(not result['exit_code'] and not result['stop_reason'], 'Final visual/scalar fitting failed')
        status = api.read(output/'training/run_status.json')
        scalar = api.read(output/'training/calibration.json')
        model = output/'training/visual/model.pt'
        fit = output/'training/visual/fit_receipt.json'
        require(status['completed'] and status['exit_code'] == 0 and status['visual_training_runs'] == 1
                and status['calibration_fits'] == 1 and status['training_videos'] == 154
                and status['calibration_videos'] == 121, 'Final fit scope/completeness differs')
        api.exact(model, status['model_sha256'])
        api.exact(output/'training/calibration.json', status['calibration_sha256'])
        require(math.isfinite(scalar['a']) and 0 <= scalar['a'] <= 1
                and scalar['solver']['success'] is True, 'Invalid or unconverged final scalar')
        seal = dict(schema='visual_calibration_deployment_seal.v1', recipe_id=scalar['recipe_id'],
            model_sha256=api.sha(model), calibration_sha256=api.sha(output/'training/calibration.json'),
            a=scalar['a'], training_videos=154, calibration_videos=121, fit_receipt_sha256=api.sha(fit),
            final_protocol_sha256=api.sha(work/REL/'final_protocol_v001.json'))
        api.save(output/'deployment_seal.json', seal)
        receipt.update(stage='four_video_runs', deployment_seal_sha256=api.sha(output/'deployment_seal.json'))
        api.save(output/'batch_receipt.json', receipt)
        arms = [dict(base_arm, name=name, entrypoint=entry) for name, entry in ENTRIES.items()]
        runtimes = api.copy_runtimes({'arms':arms}, bundle.parent/'runtime_versions')
        for arm in arms:
            name, runtime = arm['name'], runtimes[arm['name']]
            for source in (baseline/'overlay').rglob('*'):
                if source.is_file():
                    copy(source, api.contained(runtime, source.relative_to(baseline/'overlay').as_posix()))
            if name == 'CALIBRATED154':
                for source in (bundle/'candidate_overlay').rglob('*.py'):
                    copy(source, api.contained(runtime, source.relative_to(bundle/'candidate_overlay').as_posix()))
                copy(model, api.contained(runtime, MODEL_DEST))
                copy(output/'training/calibration.json', api.contained(runtime, CALIBRATION_DEST))
                api.exact(runtime/MODEL_DEST, seal['model_sha256'])
                api.exact(runtime/CALIBRATION_DEST, seal['calibration_sha256'])
            before = {key:api.sha(runtime/f.weight_path(key)) for key in base_plan['weight_sha256']}
            require(before == base_plan['weight_sha256'], 'Original154 weights differ')
            folder = output/name
            folder.mkdir()
            for task in ('pingpang', 'basketball'):
                for script, arguments in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                    check = helper.command([sys.executable, '-B', str(runtime/task/script), *arguments],
                        folder/(task+'_'+Path(script).stem+'.log'), 120, api.environment_for(arm), cwd=runtime)
                    require(not check['exit_code'] and not check['stop_reason'], 'Independent runtime preflight failed')
            records = {}
            receipt['arms'][name] = dict(entrypoint=arm['entrypoint'], weights_before=before, scopes=records)
            for scope, (media, manifest, expected, timeout) in scopes.items():
                destination = folder/scope
                result = f.common.run_arm(helper, runtime, destination, arm, engine, media, manifest, timeout)
                require(not result['exit_code'] and not result['stop_reason'], 'Incomplete '+name+'/'+scope)
                files = f.common.validate_run(destination, expected, None)
                files.update({key:api.sha(destination/key) for key in ('execution.json', 'exit_code.txt')})
                run_status = api.read(destination/'run_status.json')
                loaded = run_status['solution_info'].get('visual_calibration')
                if name == 'CALIBRATED154':
                    require(loaded is not None and all(loaded[k] == seal[k] for k in
                        ('model_sha256', 'calibration_sha256', 'a', 'recipe_id', 'training_videos', 'calibration_videos')),
                        'Candidate did not load the sealed final visual model/scalar')
                else:
                    require(loaded is None, 'Baseline unexpectedly loaded calibrated visual inference')
                records[scope] = dict(result, files=files, engine_sha256=engine['sha256'], input_manifest_sha256=manifest)
                api.save(output/'batch_receipt.json', receipt)
                print(name+'/'+scope+' complete', flush=True)
            after = {key:api.sha(runtime/f.weight_path(key)) for key in before}
            require(after == before, 'Original154 weights changed during evaluation')
            receipt['arms'][name]['weights_after'] = after
            if name == 'CALIBRATED154':
                api.exact(runtime/MODEL_DEST, seal['model_sha256'])
                api.exact(runtime/CALIBRATION_DEST, seal['calibration_sha256'])
        verify_payload(bundle)
        receipt.update(completed=True, exit_code=0, stage='complete')
    except BaseException:
        receipt.update(stage='failed', error=traceback.format_exc())
        raise
    finally:
        copy_extraction_receipts(cache, output/'extraction')
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        api.save(output/'batch_receipt.json', receipt)
        (output/'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')


def fetch_model(client, name, cfg):
    parent = EXP/'runs'/('server_'+name+'_v001')
    destination = max(p for p in parent.glob('collection_*') if p.is_dir())
    collection = api.read(next(destination.glob('collection_*.json')))
    relative = 'runs/final_v001/training/visual/model.pt'
    rows = [row for row in collection['excluded'] if row['path'] == relative]
    fit_path = destination/'extracted/runs/final_v001/training/visual/fit_receipt.json'
    if not rows or not fit_path.is_file():
        return
    require(len(rows) == 1 and rows[0]['bytes'] < 10000000, 'Unexpected final checkpoint inventory')
    row = rows[0]
    require(api.read(fit_path)['model_sha256'] == row['sha256'], 'Final checkpoint differs from fit receipt')
    target = destination/'extracted'/relative
    partial = target.with_suffix('.pt.partial')
    require(not target.exists() and not partial.exists(), 'Checkpoint target already exists')
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        sftp.get(cfg['server_base']+'/'+relative, str(partial))
    api.exact(partial, row['sha256'], row['bytes'])
    partial.rename(target)
    api.save(destination/'final_model_collection.json', dict(path=relative, sha256=row['sha256'], bytes=row['bytes'],
                                                           stem_cache_downloaded=False, inner_models_downloaded=0))
    print(json.dumps(dict(final_model_downloaded=True, bytes=row['bytes'], sha256=row['sha256'])), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare', type=Path)
    ap.add_argument('--plan-dir', type=Path, default=EXP/'runs/final_plan_v001')
    ap.add_argument('--bundle-root', type=Path)
    ap.add_argument('--local-workspace', type=Path)
    ap.add_argument('--output', type=Path)
    args, remaining = ap.parse_known_args()
    if args.prepare:
        require(not remaining, 'Unexpected preparation arguments')
        prepare(args.prepare.resolve(), args.plan_dir.resolve())
    elif args.bundle_root:
        require(not remaining, 'Unexpected bundle arguments')
        if args.local_workspace:
            require(args.output is None, 'Local checks cannot train or infer')
            inspect(args.bundle_root.resolve(), args.local_workspace.resolve())
            print('Local final plan/media/runtime references verified; remote-only stem awaits deploy verification', flush=True)
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        api.exact(ROOT/TRANSPORT_REL, TRANSPORT_SHA)
        transport = module('final_calibrated_existing_transport', ROOT/TRANSPORT_REL)
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        old_helper = transport.helper

        def helper():
            existing = old_helper()
            collect = existing.collect

            def collect_with_final_model(client, name, cfg):
                collect(client, name, cfg)
                fetch_model(client, name, cfg)

            existing.collect = collect_with_final_model
            return existing

        transport.helper = helper
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
