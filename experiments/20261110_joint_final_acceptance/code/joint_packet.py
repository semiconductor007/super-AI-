"""Local overlay preparation; explicit server execution of two basketball arms and original joint runner."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
REL = 'experiments/20261110_joint_final_acceptance'
TRANSPORT = 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
API_DIR = ROOT/'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle/code'
BB_ROOT = '/mnt/storage/basketball_linyh_holdout_20261016'
BB_AUDIT = BB_ROOT+'/experiments/20261016_basketball_identity_audit'
VISUAL = '/mnt/storage/experiments/20261110_visual_calibration/server_batches/final154_v001/runtime_versions/CALIBRATED154/participant'
ENTRIES = dict(D1_L2='participant.bb_tracklet_link_v1.solution:Solution',
               C01='participant.bb_cluster_link_v1.solution:Solution')
FIXED = dict(server_base='/mnt/storage/'+REL+'/server_batches/joint_v001', timeout_seconds=0,
    verify_command=['python', '-B', 'code/joint_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/joint_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/acceptance_v001'],
    status_paths=['runs/acceptance_v001/batch_receipt.json'])


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


api = module('joint_existing_api', (CODE if (CODE/'run_external130_batch.py').exists() else API_DIR)/'run_external130_batch.py')


def require(value, message):
    if not value:
        raise ValueError(message)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def prepare(packet, package):
    require(packet.is_relative_to(EXP/'runs') and not packet.exists(), 'Use a new local packet directory')
    manifest = api.read(package/'manifest.json')
    require(manifest['schema'] == 'joint_visual154_c01.v1' and manifest['local_passed'], 'Joint package is not sealed')
    bundle = packet/'bundle'
    bundle.mkdir(parents=True)
    copy(package/'manifest.json', bundle/'joint_manifest.json')
    rows = []
    for item in manifest['files']:
        name = item['path']
        source = api.contained(package, name)
        api.exact(source, item['sha256'], item['bytes'])
        row = dict(item)
        if item['bytes'] <= 500000:
            row['overlay'] = 'overlay/'+name
            copy(source, bundle/row['overlay'])
        elif '/public_data/' in name or name == 'participant/basketball/participant/weights/player.onnx':
            row['server_path'] = '/mnt/storage/'+name
        elif name.startswith('participant/basketball/participant/weights/'):
            row['server_path'] = BB_ROOT+'/'+name
        else:
            require(name.startswith('participant/pingpang/'), 'Unknown large asset: '+name)
            row['server_path'] = VISUAL+'/'+name.removeprefix('participant/')
        rows.append(row)
    # Reuse the already executed TrackEval adapter and its historical file hashes.
    mirror = 'C:/Users/user/AppData/Local/Temp/comb-audit-20261020'
    ref = 'bfcc79f242d31af899a4cd03f208a68eb4a6e039:'
    def git_bytes(name):
        return subprocess.check_output(['git', '-C', mirror, 'show', ref+name])
    old = 'experiments/20261016_basketball_identity_audit/'
    scoring = git_bytes(old+'code/standard_metrics.py')
    (bundle/'code').mkdir()
    (bundle/'code/standard_metrics.py').write_bytes(scoring)
    previous = json.loads(git_bytes(old+'analysis/gpu_holdout_v1/GPU_holdout_v1/protocol.json'))
    vendor = [{'server_path':p, 'sha256':h} for p,h in previous['hashes'].items() if '/vendor/TrackEval/' in p]
    api.exact(bundle/'code/standard_metrics.py', previous['hashes'][BB_AUDIT+'/code/standard_metrics.py'])
    bb_trials = json.loads(git_bytes('experiments/20261017_basketball_public_regression/analysis/public_L2_v2/runs/GPU_public_L2_v2/trials.json'))
    bb_engine, bb_hash = next(iter(bb_trials['D1_L2_1']['engine_hashes'].items()))
    engines = dict(basketball=dict(relative_cache_path=bb_engine, sha256=bb_hash,
        server_path=BB_AUDIT+'/runs/GPU_holdout_v1/engine_D1/'+bb_engine),
        pingpang=dict(relative_cache_path='8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
        sha256='dfd9c512c85d8f7ef43fff5040187a01e098ee27c330f887b83d8768a6f4786e',
        server_path='/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/runs/acceptance_v001/runs/pingpang_cold/trt_cache/8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine'))
    for source in (Path(__file__), API_DIR/'run_external130_batch.py', API_DIR/'public_heads_batch.py'):
        copy(source, bundle/'code'/source.name)
    contract = dict(schema='joint_final_acceptance.v1', files=rows, entries=ENTRIES, engines=engines,
        manifest_sha256=api.sha(package/'manifest.json'), scoring_references=vendor,
        trackeval_root=BB_AUDIT+'/vendor/TrackEval',
        selection=dict(metric='0.6 * standard TrackEval IDF1 + 0.4 * standard TrackEval MOTA',
            c01_score_must_not_decrease=True, c01_minimum_infer_fps=50, target_infer_fps=55),
        server_base=FIXED['server_base'], namespace_global_mutation=False, training_runs=0,
        remote_references_verified=False, poll_seconds=300)
    api.save(bundle/'contract.json', contract)
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle/'PAYLOAD_MANIFEST.json', dict(files=files, labels_included=True,
        label_scope='already public regression labels only', raw_media_included=False))
    inspect(bundle, package)
    archive = packet/'joint_acceptance_overlay_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for row in files:
            stream.write(bundle/row['path'], row['path'])
        stream.write(bundle/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    api.save(packet/'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(json.dumps(dict(packet=str(packet), bytes=archive.stat().st_size, sha256=api.sha(archive),
        overlay_files=sum('overlay' in r for r in rows), reused_files=sum('server_path' in r for r in rows),
        local_checked=True, network_calls=0, model_runs=0)), flush=True)


def inspect(bundle, package=None):
    payload = api.read(bundle/'PAYLOAD_MANIFEST.json')
    for row in payload['files']:
        api.exact(api.contained(bundle, row['path']), row['sha256'], row['bytes'])
    require({p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()} ==
            {r['path'] for r in payload['files']} | {'PAYLOAD_MANIFEST.json'}, 'Payload inventory differs')
    contract = api.read(bundle/'contract.json')
    require(contract['schema'] == 'joint_final_acceptance.v1' and contract['server_base'] == FIXED['server_base']
            and contract['entries'] == ENTRIES, 'Unexpected joint batch')
    api.exact(bundle/'joint_manifest.json', contract['manifest_sha256'])
    manifest = api.read(bundle/'joint_manifest.json')
    require([{k:r[k] for k in ('path','bytes','sha256')} for r in contract['files']] ==
            [{k:r[k] for k in ('path','bytes','sha256')} for r in manifest['files']], 'Reconstruction manifest differs')
    for row in contract['files']:
        source = api.contained(package, row['path']) if package else (
            api.contained(bundle, row['overlay']) if 'overlay' in row else Path(row['server_path']))
        api.exact(source, row['sha256'], row['bytes'])
    if package is None:
        for row in [*contract['scoring_references'], *contract['engines'].values()]:
            api.exact(Path(row['server_path']), row['sha256'])
    return contract, manifest


def environment():
    return api.environment_for(dict(clear_environment_exact=['SOLUTION','PYTHONPATH','DECODER','TIMEOUT_SEC'],
        clear_environment_prefixes=['PINGPANG_', 'BB_', 'CONTACT_', 'TABLE_', 'VISUAL_'],
        environment_set=dict(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8',
            MKL_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1')))


def check_output(folder, task, runtime, engine):
    status = api.read(folder/'run_status.json')
    expected = api.read(runtime/task/'public_data/manifest.json')['videos']
    require(status['status'] == 'ok' and status['validation']['n_errors'] == 0
        and status['validation']['n_warnings'] == 0 and status['totals']['cpu_fallback'] == 0
        and [(v['video_id'],v['frames']) for v in status['videos']] == [(v['video_id'],v['n_frames']) for v in expected]
        and all(v['status'] == 'ok' for v in status['videos'])
        and status['performance']['total_frames'] == sum(v['n_frames'] for v in expected)
        and status['solution_info']['backend'] == 'tensorrt_cached'
        and status['timing']['engine_build_sec'] == 0, 'Invalid/incomplete or changed-backend '+task+' output')
    api.exact(folder/'trt_cache'/engine['relative_cache_path'], engine['sha256'])
    if task == 'basketball':
        require(status['solution_info']['embedding_providers'][0] == 'CUDAExecutionProvider', 'Basketball appearance backend changed')
    else:
        loaded = status['solution_info']['visual_calibration']
        for field, name in [('model_sha256','model.pt'),('calibration_sha256','calibration.json')]:
            require(loaded[field] == api.sha(runtime/'pingpang/participant/weights/visual_calibration_v001'/name), 'Visual model identity differs')
    return dict(files={n:api.sha(folder/n) for n in ('predictions.jsonl','run_status.json')},
        infer_fps=status['performance']['infer_fps'], performance=status['performance'], timing=status['timing'],
        backend=status['solution_info']['backend'])


def score_basketball(runtime, output, metrics):
    m, clear, identity = metrics
    truth = m.group(m.rows(runtime/'basketball/public_data/gt_public.jsonl'))
    videos = api.read(runtime/'basketball/public_data/manifest.json')['videos']
    results = {}
    for arm in ENTRIES:
        pred = m.group(m.rows(output/arm/'predictions.jsonl'))
        cr, ir = {}, {}
        for video in videos:
            vid = video['video_id']
            data = m.data_for(truth[vid], pred[vid], video['n_frames'])
            cr[vid], ir[vid] = clear.eval_sequence(data), identity.eval_sequence(data)
        value = m.plain(dict(CLEAR=clear.combine_sequences(cr), Identity=identity.combine_sequences(ir)))
        value['weighted_standard_score'] = .6*value['Identity']['IDF1']+.4*value['CLEAR']['MOTA']
        results[arm] = value
    api.save(output/'basketball_trackeval.json', dict(scope='Public local TrackEval regression; not official platform score', arms=results))
    return results


def execute(bundle, output):
    contract, manifest = inspect(bundle)
    if output is None:
        print('Payload, existing runtime assets, engines and scorer hashes verified; no model run', flush=True)
        return
    require(sys.platform == 'linux' and bundle.parent == Path(FIXED['server_base'])
        and output == bundle.parent/'runs/acceptance_v001', 'Only the independent research server directory is allowed')
    output.mkdir(parents=True, exist_ok=False)
    helper, env, started = api.helper_module(), environment(), time.perf_counter()
    receipt = dict(completed=False, exit_code=1, stage='preflight', pid=os.getpid(), arms={},
        manifest_sha256=contract['manifest_sha256'], engines=contract['engines'], training_runs=0,
        captain_modified=False, namespace_global_mutation=False)
    api.save(output/'batch_receipt.json', receipt)
    def run(cmd, log, cwd=None):
        result = helper.command(cmd, output/log, float('inf'), env, cwd=cwd)
        require(result['exit_code'] == 0 and not result['stop_reason'], 'Command failed: '+log)
        return result
    def seed_cache(folder, task):
        engine = contract['engines'][task]
        copy(engine['server_path'], folder/'trt_cache'/engine['relative_cache_path'])
    runtime = bundle.parent/'runtime/participant'
    try:
        official = Path('/mnt/storage/participant')
        run(['nvidia-smi','-L'], 'gpu_inventory.log')
        run(['nvidia-smi','--id=0','--query-compute-apps=pid,process_name','--format=csv,noheader'], 'gpu_idle.log')
        require(not (output/'gpu_idle.log').read_text().strip(), 'GPU 0 already occupied')
        for task in ('pingpang','basketball'):
            for name,args in [('integrity.py',['--verify']),('scripts/check_env.py',[])]:
                run([sys.executable,'-B',str(official/task/name),*args], task+'_'+Path(name).stem+'.log', official)
        require(not runtime.parent.exists(), 'Independent runtime already exists')
        for row in contract['files']:
            source = bundle/row['overlay'] if 'overlay' in row else Path(row['server_path'])
            target = api.contained(runtime.parent, row['path'])
            copy(source, target)
            api.exact(target, row['sha256'], row['bytes'])
        api.save(output/'reconstruction.json', dict(manifest_sha256=contract['manifest_sha256'], files=manifest['files'], all_exact=True))
        m = module('joint_standard_metrics', bundle/'code/standard_metrics.py')
        CLEAR, Identity = m.setup(Path(contract['trackeval_root']))
        clear, identity = CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}), Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear, identity)
        # Probe only a private namespace. Never change /participant in the parent namespace.
        namespace = ['unshare','--mount','--propagation','private','bash','-c',
            'mount --bind "$1" /participant && exec bash /participant/run_all.sh "$2" "$3"', 'joint', str(runtime)]
        probe = helper.command(['unshare','--mount','--propagation','private','bash','-c',
            'mount --bind "$1" /participant && test /participant/run_all.sh -ef "$1/run_all.sh"', 'joint', str(runtime)],
            output/'namespace_check.log', 30, env)
        receipt['namespace_available'] = probe['exit_code'] == 0
        for name, entry in ENTRIES.items():
            receipt.update(stage=name)
            api.save(output/'batch_receipt.json', receipt)
            folder = output/name
            seed_cache(folder, 'basketball')
            result = run([sys.executable,'-B',str(runtime/'basketball/run.py'),'--input',str(runtime/'basketball/public_data'),
                '--output',str(folder),'--solution',entry,'--decoder','gpu'], name+'/console.log', runtime)
            receipt['arms'][name] = dict(entrypoint=entry, process=result, **check_output(folder,'basketball',runtime,contract['engines']['basketball']))
        api.save(output/'basketball_sealed_before_scoring.json', receipt['arms'])
        scores = score_basketball(runtime, output, (m,clear,identity))
        use_new = scores['C01']['weighted_standard_score'] >= scores['D1_L2']['weighted_standard_score'] and receipt['arms']['C01']['infer_fps'] >= 50
        selected = 'C01' if use_new else 'D1_L2'
        receipt.update(selected_basketball=selected, selection=contract['selection'])
        if not use_new:
            target = runtime/'basketball/participant/solution.py'
            target.write_text('"""Joint acceptance: frozen D1_L2 fallback."""\nfrom .bb_tracklet_link_v1.solution import Solution\n', encoding='utf-8')
            receipt['fallback_default_sha256'] = api.sha(target)
        if receipt['namespace_available']:
            receipt['stage'] = 'original_run_all'
            inputs = bundle.parent/'joint_input'
            inputs.mkdir()
            for task in ('pingpang','basketball'):
                (inputs/task).symlink_to(runtime/task/'public_data', target_is_directory=True)
                seed_cache(output/'joint'/task, task)
            api.save(output/'batch_receipt.json', receipt)
            receipt['joint_process'] = run(namespace+[str(inputs),str(output/'joint')], 'joint_console.log', runtime)
            receipt['joint'] = {task:check_output(output/'joint'/task,task,runtime,contract['engines'][task]) for task in ('pingpang','basketball')}
            receipt.update(completed=True, exit_code=0, stage='complete')
        else:
            # Keep useful single-task validation if the container denies mount namespaces.
            folder = output/'pingpang_standalone'
            seed_cache(folder, 'pingpang')
            run([sys.executable,'-B',str(runtime/'pingpang/run.py'),'--input',str(runtime/'pingpang/public_data'),
                '--output',str(folder),'--solution','participant.solution:Solution','--decoder','gpu'], 'pingpang_standalone/console.log', runtime)
            receipt['pingpang_standalone'] = check_output(folder,'pingpang',runtime,contract['engines']['pingpang'])
            receipt.update(stage='joint_pending_namespace', exit_code=2)
        for row in contract['files']:
            if selected == 'D1_L2' and row['path'] == 'participant/basketball/participant/solution.py':
                continue
            api.exact(runtime.parent/row['path'], row['sha256'], row['bytes'])
    except BaseException:
        receipt.update(completed=False, exit_code=1, stage='failed', error=traceback.format_exc())
        raise
    finally:
        receipt['wall_seconds'] = time.perf_counter()-started
        api.save(output/'batch_receipt.json', receipt)
        (output/'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')
    require(receipt['completed'], 'Single-task results saved; original joint run still needs namespace support')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--package-root', type=Path, default=EXP/'runs/joint_package_v002')
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--local-check', action='store_true')
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        require(not remaining, 'Unexpected arguments')
        prepare(args.prepare.resolve(), args.package_root.resolve())
    elif args.bundle_root:
        require(not remaining, 'Unexpected arguments')
        if args.local_check:
            require(args.output is None, 'No local model execution')
            inspect(args.bundle_root.resolve(), args.package_root.resolve())
            print('Local overlay and reconstructed member identities verified; remote checks pending')
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        api.exact(ROOT/TRANSPORT, TRANSPORT_SHA)
        transport = module('joint_existing_transport', ROOT/TRANSPORT)
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
