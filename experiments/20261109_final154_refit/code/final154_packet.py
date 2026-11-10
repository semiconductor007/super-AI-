"""Package one final154 graph and run it once on each fixed external/public set."""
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
DEADLINE = EXP.parent / '20261109_deadline_visual_release'
OLD_PUBLIC = DEADLINE / 'runs/packet_v002/bundle'
EXTERNAL = EXP.parent / '20261109_external130_fixed_comparison/runs/packet_v001/bundle'
if not (CODE / 'run_deadline_public.py').exists():
    sys.path.insert(0, str(EXTERNAL / 'code'))
    sys.path.insert(0, str(DEADLINE / 'code'))
import run_deadline_public as common


api, require = common.api, common.require
RUNS = EXP / 'runs'
EXTERNAL_STAGE = Path('/mnt/storage/experiments/20261109_visual_external_gate/'
                      'server_batches/external_v002/staged_media')
PUBLIC_PLAN_SHA = '6496012d769e47fec95cf9b9761a8ab497e0cced3734cb37b01aec169f50af50'
ENTRY = {'CHANNEL_TABLE': 'participant.table_guard_v001.channel_solution:Solution',
         'VISUAL_SHORTLIST': common.VISUAL_ENTRY}
WEIGHTS = {'dense': 'channel_adaptation_v001/dense/model.pt',
           'window': 'channel_adaptation_v001/window/model.pt',
           'gap': 'masked_gap_v001/model.json', 'table': 'table_guard_v001/model_final.pth',
           'table_metadata': 'table_guard_v001/metadata.json', 'visual': 'channel_visual_shortlist_v001/model.pt'}
FIXED = dict(server_base='/mnt/storage/experiments/20261109_final154_refit/server_batches/evaluation_v001',
             timeout_seconds=1800,
             verify_command=['python', '-B', 'code/final154_packet.py', '--bundle-root', '.'],
             execute_command=['python', '-u', '-B', 'bundle/code/final154_packet.py', '--bundle-root', 'bundle',
                              '--output', 'runs/final154_v001'],
             status_paths=['runs/final154_v001/batch_receipt.json'])


def weight_path(name):
    return 'pingpang/participant/weights/' + WEIGHTS[name]


def inspect(bundle, workspace=None):
    api.verify_payload(bundle)
    api.exact(bundle / 'external_plan.json', common.BASE_PLAN_SHA)
    api.exact(bundle / 'public_plan.json', PUBLIC_PLAN_SHA)
    external, public, activation, plan = (api.read(bundle / name) for name in
        ('external_plan.json', 'public_plan.json', 'activation.json', 'final_plan.json'))
    chain = activation['chain']
    require(activation['schema'] == 'final154_activation.v1' and activation['training_authorized']
            and activation['activated'] and chain in ENTRY and chain == plan['chain'] and
            api.sha(bundle / 'activation.json') == plan['activation_sha256'], 'Unsealed final154 activation')
    channel, = (a for a in external['arms'] if a['name'] == 'CHANNEL_TABLE')
    require(channel in public['arms'] and external['engine'] == public['engine'], 'Base or engine differs')
    api.verify_sources({'arms': [channel]}, workspace)
    expected = set(WEIGHTS) if chain == 'VISUAL_SHORTLIST' else set(WEIGHTS) - {'visual'}
    require(set(plan['weight_sha256']) == expected, 'Incomplete final weight set')
    for name, digest in plan['weight_sha256'].items():
        api.exact(api.contained(bundle / 'overlay', weight_path(name)), digest)
    if chain == 'VISUAL_SHORTLIST':
        for row in public['visual_overlay']:
            if row['path'] != common.VISUAL_WEIGHT:
                api.exact(api.contained(bundle / 'overlay', row['path']), row['sha256'], row['bytes'])
    data = external['data']
    media = Path(workspace) / data['original_directory'] if workspace else EXTERNAL_STAGE
    api.exact(media / 'manifest.json', data['manifest_sha256'])
    for row in data['clips']:
        api.exact(api.contained(media, row['path']), row['sha256'], row['bytes'])
    external_expected = [(r['video_id'], r['n_frames']) for r in data['clips']]
    public_media = Path(workspace) / common.LOCAL_PUBLIC if workspace else common.PUBLIC
    public_expected = common.public_input(public, public_media)
    if workspace is None:
        engine = external['engine']
        api.exact(Path(engine['server_path']), engine['sha256'], engine['bytes'])
    return channel, external['engine'], plan, {
        'external130': (media, data['manifest_sha256'], external_expected, 900),
        'public15': (public_media, common.PUBLIC_SHA, public_expected, 300),
    }


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def prepare(packet, table):
    require(packet.is_relative_to(RUNS) and not packet.exists(), 'Use a new final154 packet directory')
    activation = RUNS / 'activation_v001.json'
    gate = api.read(activation)
    digest = api.sha(activation)
    chain = gate['chain']
    paths, hashes = {}, {}
    for name in ('dense', 'window'):
        fit = RUNS / (name + '_v001')
        receipt = api.read(fit / 'fit_result.json')
        require(receipt['training_videos'] == 154, 'Non-final event fit: ' + name)
        paths[name], hashes[name] = fit / 'model.pt', receipt['model_sha256']
    gap = api.read(RUNS / 'gap_fit_v001/report.json')
    require(gap['chain'] == chain, 'Gap fit graph changed')
    paths['gap'], hashes['gap'] = ROOT / gap['weights']['path'], gap['weights']['sha256']
    paths['table'], paths['table_metadata'] = table / 'model_final.pth', table / 'metadata.json'
    hashes['table'] = api.read(paths['table_metadata'])['weights_sha256']
    hashes['table_metadata'] = api.sha(paths['table_metadata'])
    if chain == 'VISUAL_SHORTLIST':
        visual = api.read(RUNS / 'rgb_fit_v001/run_status.json')
        require(visual['activation_sha256'] == digest and visual['training_videos'] == 154, 'Non-final RGB fit')
        paths['visual'] = RUNS / 'rgb_fit_v001/deployment/model.pt'
        hashes['visual'] = visual['fit']['model_sha256']
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    for name, source in paths.items():
        api.exact(source, hashes[name])
        copy(source, bundle / 'overlay' / weight_path(name))
    if chain == 'VISUAL_SHORTLIST':
        for row in api.read(OLD_PUBLIC / 'plan.json')['visual_overlay']:
            if row['path'] != common.VISUAL_WEIGHT:
                copy(OLD_PUBLIC / 'visual_overlay' / row['path'], bundle / 'overlay' / row['path'])
    for source in (Path(__file__), DEADLINE / 'code/run_deadline_public.py',
                   EXTERNAL / 'code/run_external130_batch.py', EXTERNAL / 'code/public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    copy(activation, bundle / 'activation.json')
    copy(EXTERNAL / 'data/runtime_plan_v001.json', bundle / 'external_plan.json')
    copy(OLD_PUBLIC / 'plan.json', bundle / 'public_plan.json')
    api.save(bundle / 'final_plan.json', dict(chain=chain, activation_sha256=digest, weight_sha256=hashes))
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False, files=files))
    inspect(bundle, ROOT)
    archive = packet / 'final154_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
                                     archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))


def execute(bundle, output):
    base, engine, plan, scopes = inspect(bundle)
    if output is None:
        print('Final154 assets and both fixed scopes verified; no inference', flush=True)
        return
    require(sys.platform == 'linux', 'GPU evaluation is server-only')
    output.mkdir(parents=True, exist_ok=False)
    helper, started = api.helper_module(), time.perf_counter()
    arm = dict(base, name='FINAL154', entrypoint=ENTRY[plan['chain']])
    runtime = api.copy_runtimes({'arms': [arm]}, bundle.parent / 'runtime_versions')['FINAL154']
    for source in (bundle / 'overlay').rglob('*'):
        if source.is_file():
            target = api.contained(runtime, source.relative_to(bundle / 'overlay').as_posix())
            copy(source, target)
            api.exact(target, api.sha(source), source.stat().st_size)
    runtime_weights = {name: api.sha(runtime / weight_path(name)) for name in plan['weight_sha256']}
    require(runtime_weights == plan['weight_sha256'], 'Final runtime weight identity differs')
    receipt = dict(plan, runtime_weights_before=runtime_weights, completed=False, exit_code=1, pid=os.getpid(), scopes={},
                   started_utc=datetime.now(timezone.utc).isoformat())
    api.save(output / 'batch_receipt.json', receipt)
    try:
        for task in ('pingpang', 'basketball'):
            for name, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                result = helper.command([sys.executable, '-B', str(runtime / task / name), *args],
                    output / (task + '_' + Path(name).stem + '.log'), 120, api.environment_for(arm), cwd=runtime)
                require(not result['exit_code'] and not result['stop_reason'], 'Preflight failure: ' + name)
        for name, (media, manifest, expected, timeout) in scopes.items():
            folder = output / name
            result = common.run_arm(helper, runtime, folder, arm, engine, media, manifest, timeout)
            require(not result['exit_code'] and not result['stop_reason'], 'Incomplete ' + name)
            files = common.validate_run(folder, expected, plan['weight_sha256'].get('visual'))
            files.update({f: api.sha(folder / f) for f in ('execution.json', 'exit_code.txt')})
            receipt['scopes'][name] = dict(result, engine_sha256=engine['sha256'], input_manifest_sha256=manifest, files=files)
            api.save(output / 'batch_receipt.json', receipt)
            print(name + ' complete', flush=True)
        runtime_after = {name: api.sha(runtime / weight_path(name)) for name in plan['weight_sha256']}
        require(runtime_after == runtime_weights, 'Final runtime weights changed during evaluation')
        receipt.update(runtime_weights_after=runtime_after, completed=True, exit_code=0)
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter()-started, ended_utc=datetime.now(timezone.utc).isoformat())
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code']) + '\n', encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--table-dir', type=Path)
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        if not args.table_dir:
            parser.error('--prepare needs --table-dir')
        prepare(args.prepare.resolve(), args.table_dir.resolve())
    elif args.bundle_root:
        execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        path = EXP.parent / '20261105_coverage_aware_events/code/dense_runtime_transport.py'
        api.exact(path, 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059')
        spec = importlib.util.spec_from_file_location('final154_transport', path)
        transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transport)
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
