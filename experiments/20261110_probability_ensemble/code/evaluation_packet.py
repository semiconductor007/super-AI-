"""Package and evaluate the fixed154 baseline/ensemble using existing batch helpers."""
import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
FINAL = ROOT / 'experiments/20261109_final154_refit'
BASE_PACKET = FINAL / 'runs/evaluation_packet_v002/bundle'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


f = module('sealed_final154_batch', CODE / 'final154_packet.py' if (CODE / 'final154_packet.py').exists()
           else FINAL / 'code/final154_packet.py')
api, require = f.api, f.require
f.WEIGHTS['balanced_dense'] = 'dense_ensemble_v001/source_balanced154.pt'
ENTRIES = dict(BASE154='participant.table_guard_v001.channel_solution:Solution',
               ENSEMBLE154='participant.dense_ensemble_v001.solution:Solution')
FIXED = dict(server_base='/mnt/storage/experiments/20261110_probability_ensemble/server_batches/pair_v001',
    timeout_seconds=2400,
    verify_command=['python', '-B', 'code/evaluation_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/evaluation_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/pair_v001'],
    status_paths=['runs/pair_v001/batch_receipt.json'])


def inspect(bundle, workspace=None):
    inputs = f.inspect(bundle, workspace)
    policy = api.read(bundle / 'ensemble_plan.json')
    require(policy['entries'] == ENTRIES and policy['weights'] == [0.5, 0.5]
            and policy['target_inference_fps'] == 55, 'Fixed comparison policy changed')
    require(inputs[2]['weight_sha256']['balanced_dense'] == policy['balanced_dense_sha256'],
            'Additional dense identity differs')
    return inputs


def prepare(packet, balanced):
    require(packet.is_relative_to(EXP / 'runs') and not packet.exists(), 'Use a new packet directory')
    fit = api.read(balanced.parent / 'fit_result.json')
    require(fit['training_videos'] == 154 and fit['epochs'] == 80 and fit['optimizer_steps'] == 1760,
            'Expected one completed fixed-epoch154 dense fit')
    api.exact(balanced, fit['model_sha256'])
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    for source in BASE_PACKET.rglob('*'):
        if source.is_file() and source.name != 'PAYLOAD_MANIFEST.json':
            f.copy(source, bundle / source.relative_to(BASE_PACKET))
    f.copy(balanced, bundle / 'overlay' / f.weight_path('balanced_dense'))
    overlay = EXP / 'versions/v001/participant'
    for source in overlay.rglob('*.py'):
        f.copy(source, bundle / 'overlay' / source.relative_to(overlay))
    f.copy(Path(__file__), bundle / 'code/evaluation_packet.py')
    f.copy(EXP / 'protocol_v001.json', bundle / 'ensemble_protocol.json')
    f.copy(EXP / 'speed_budget_v001.json', bundle / 'speed_budget.json')
    plan = api.read(bundle / 'final_plan.json')
    plan['weight_sha256']['balanced_dense'] = fit['model_sha256']
    api.save(bundle / 'final_plan.json', plan)
    api.save(bundle / 'ensemble_plan.json', dict(entries=ENTRIES, weights=[0.5, 0.5],
        target_inference_fps=55, balanced_dense_sha256=fit['model_sha256'],
        training_fit_receipt_sha256=api.sha(balanced.parent / 'fit_result.json'),
        scopes=['external130', 'public15'], order=list(ENTRIES), additional_visual_forwards=0))
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False, files=files))
    inspect(bundle, ROOT)
    archive = packet / 'ensemble154_pair_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(dict(packet=str(packet), bytes=archive.stat().st_size, sha256=api.sha(archive),
               members=len(files), network_calls=0), flush=True)


def execute(bundle, output):
    base, engine, plan, scopes = inspect(bundle)
    if output is None:
        print('Frozen154 pair, four runs and source media verified; no inference', flush=True)
        return
    require(sys.platform == 'linux', 'Full video evaluation requires the GPU instance')
    output.mkdir(parents=True, exist_ok=False)
    helper, started = api.helper_module(), time.perf_counter()
    receipt = dict(completed=False, exit_code=1, pid=os.getpid(), arms={},
        started_utc=datetime.now(timezone.utc).isoformat(), engine_sha256=engine['sha256'],
        plan_sha256=api.sha(bundle / 'ensemble_plan.json'))
    api.save(output / 'batch_receipt.json', receipt)
    try:
        for label, cmd in (
            ('gpu_inventory', ['nvidia-smi', '-L']),
            ('gpu_busy', ['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])):
            log = output / (label + '.log')
            check = helper.command(cmd, log, 120, api.environment_for(base), cwd=Path(base['server_runtime']))
            require(not check['exit_code'] and not check['stop_reason'], 'GPU preflight failed')
            if label == 'gpu_busy':
                require(log.read_text().strip() in ('', 'No running processes found'), 'GPU0 is occupied')
        arms = [dict(base, name=name, entrypoint=entry) for name, entry in ENTRIES.items()]
        runtimes = api.copy_runtimes({'arms': arms}, bundle.parent / 'runtime_versions')
        for arm in arms:
            name, runtime = arm['name'], runtimes[arm['name']]
            for source in (bundle / 'overlay').rglob('*'):
                if source.is_file():
                    target = api.contained(runtime, source.relative_to(bundle / 'overlay').as_posix())
                    f.copy(source, target)
                    api.exact(target, api.sha(source), source.stat().st_size)
            before = {key: api.sha(runtime / f.weight_path(key)) for key in plan['weight_sha256']}
            require(before == plan['weight_sha256'], 'Runtime weights differ')
            folder = output / name
            folder.mkdir()
            for task in ('pingpang', 'basketball'):
                for script, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                    result = helper.command([sys.executable, '-B', str(runtime / task / script), *args],
                        folder / (task + '_' + Path(script).stem + '.log'), 120, api.environment_for(arm), cwd=runtime)
                    require(not result['exit_code'] and not result['stop_reason'], 'Official preflight failure')
            records = {}
            receipt['arms'][name] = dict(entrypoint=arm['entrypoint'], weights_before=before, scopes=records)
            for scope, (media, manifest, expected, timeout) in scopes.items():
                destination = folder / scope
                result = f.common.run_arm(helper, runtime, destination, arm, engine, media, manifest, timeout)
                require(not result['exit_code'] and not result['stop_reason'], 'Incomplete ' + name + '/' + scope)
                files = f.common.validate_run(destination, expected, None)
                files.update({key: api.sha(destination / key) for key in ('execution.json', 'exit_code.txt')})
                status = api.read(destination / 'run_status.json')
                loaded = status['solution_info'].get('dense_probability_ensemble')
                if name == 'ENSEMBLE154':
                    require(loaded and loaded['additional_dense_sha256'] == before['balanced_dense']
                            and loaded['weights'] == [0.5, 0.5], 'Candidate did not load the frozen extra head')
                else:
                    require(loaded is None, 'Baseline accidentally enabled ensemble')
                records[scope] = dict(result, files=files, engine_sha256=engine['sha256'],
                                     input_manifest_sha256=manifest)
                api.save(output / 'batch_receipt.json', receipt)
                print(name + '/' + scope + ' complete', flush=True)
            after = {key: api.sha(runtime / f.weight_path(key)) for key in before}
            require(before == after, 'Runtime weights changed during inference')
            receipt['arms'][name]['weights_after'] = after
        api.verify_payload(bundle)
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code']) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--balanced-weight', type=Path)
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        require(args.balanced_weight is not None, '--prepare needs --balanced-weight')
        prepare(args.prepare.resolve(), args.balanced_weight.resolve())
    elif args.bundle_root:
        if args.local_workspace:
            require(args.output is None, 'Local check cannot run video inference')
            inspect(args.bundle_root.resolve(), args.local_workspace.resolve())
            print('Local frozen packet/source check passed', flush=True)
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        transport = module('existing_dense_transport', ROOT / 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py')
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
