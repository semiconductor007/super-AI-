"""Prepare/verify a small ROI probe packet; use the existing persistent transport.

Preparing or --check never connects to the GPU server. The archive contains
code and frozen metadata only; model/media files remain external hash references.
"""
from __future__ import annotations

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
SOURCE = ROOT / 'experiments/20261107_pose_gap_runtime'
API_CODE = ROOT / 'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle/code'
FIXED = dict(server_base='/mnt/storage/experiments/20261110_selective_ball_recheck/server_batches/probe_v001',
    timeout_seconds=900,
    verify_command=['python', '-B', 'code/probe_packet.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/probe_packet.py', '--bundle-root', 'bundle',
                     '--output', 'runs/probe_v001'],
    status_paths=['runs/probe_v001/batch_receipt.json'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


# These are exactly final154_packet.api and its process helper, reused without
# carrying irrelevant event weights, evaluation manifests, or model imports.
api = module('roi_existing_batch_api', (CODE if (CODE / 'run_external130_batch.py').exists()
                                     else API_CODE) / 'run_external130_batch.py')
probe = module('roi_probe_gpu', CODE / 'probe_gpu.py')
require = probe.require


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def inspect(bundle, workspace=None):
    api.verify_payload(bundle)
    contract = api.read(bundle / 'runtime_contract.json')
    if workspace is not None:
        project = workspace / 'participant/pingpang'
        # Verify protocol/source provenance as well as the self-contained packet.
        for name, digest in contract['source_inputs_sha256'].items():
            api.exact(api.contained(workspace, name), digest)
    else:
        project = Path(contract['server_project'])
    return probe.verify(bundle / 'plan.json', bundle / 'runtime_contract.json',
                        project=project, local=workspace is not None)


def prepare(packet, plan):
    require(packet.is_relative_to(EXP / 'runs') and not packet.exists(), 'Use a new packet directory')
    require(plan.is_relative_to(EXP / 'runs'), 'Plan must be in this experiment')
    old_path = SOURCE / 'data/ball_channels_plan.json'
    old = api.read(old_path)
    index_path = SOURCE / 'data/ball_channels_videos.json'
    api.exact(index_path, old['local_inputs']['videos']['sha256'])
    original = {v['clip_id']: v for v in api.read(index_path)['clips']}
    development_path = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
    development = api.read(development_path)
    doc = api.read(plan)
    probe.verify_plan(doc, development['video_ids'])
    require(development['role'] == 'development' and development['count'] == 121,
            'Development policy identity changed')
    for video in doc['videos']:
        source = original[video['clip_id']]
        require(all(video[key] == source[key] for key in
                    ('clip_id', 'path', 'width', 'height', 'frame_count', 'pts_seconds', 'media_sha256')),
                'Planned video differs from original native121 index')
    bundle = packet / 'bundle'
    bundle.mkdir(parents=True)
    for source in (Path(__file__), CODE / 'probe_gpu.py',
                   API_CODE / 'run_external130_batch.py', API_CODE / 'public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    decoder = ROOT / ('experiments/20261107_gap_coordinate_frontend/versions/v001/participant/'
                      'pingpang/participant/ball_components_v001/decoder.py')
    api.exact(decoder, old['probe_runtime_sha256']['participant/ball_components_v001/decoder.py'])
    copy(decoder, bundle / 'code/probe_component_decoder.py')
    copy(plan, bundle / 'plan.json')
    protocol = EXP / 'protocol_v001.json'
    copy(protocol, bundle / 'protocol_v001.json')
    sources = (old_path, index_path, development_path, protocol, plan)
    contract = dict(schema='selective_roi_runtime.v1', plan_sha256=api.sha(plan),
        engine=old['engine'], onnx=old['onnx'], server_input_root=old['input_root'],
        server_project='/mnt/storage/participant/pingpang',
        official_runtime_sha256=old['official_runtime_sha256'],
        component_decoder_sha256=api.sha(decoder),
        source_inputs_sha256={p.relative_to(ROOT).as_posix(): api.sha(p) for p in sources},
        development_video_ids=development['video_ids'], heat_threshold=0.7, reliable_peak=0.75,
        max_components=5, input_shape=[1, 9, 288, 512], warmup_calls=1,
        compare_order=['full', 'roi'], cases=len(doc['cases']), videos=len(doc['videos']),
        labels_included=False, neural_training_runs=0, builds_allowed=False,
        environment=dict(clear_environment_exact=['SOLUTION', 'DECODER', 'PYTHONPATH', 'CUDA_VISIBLE_DEVICES'],
            clear_environment_prefixes=['PINGPANG_'], environment_set=dict(CUDA_VISIBLE_DEVICES='0',
                PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')))
    api.save(bundle / 'runtime_contract.json', contract)
    files = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=api.sha(p))
             for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False, files=files))
    # probe.verify looks up the frozen decoder alongside its loaded runner.
    bundled_probe = module('roi_bundled_probe', bundle / 'code/probe_gpu.py')
    bundled_probe.verify(bundle / 'plan.json', bundle / 'runtime_contract.json',
                         ROOT / 'participant/pingpang', local=True)
    api.verify_payload(bundle)
    archive = packet / 'selective_roi_probe_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files] + ['PAYLOAD_MANIFEST.json']:
            stream.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(dict(packet=str(packet), cases=len(doc['cases']), videos=len(doc['videos']),
        bytes=archive.stat().st_size, sha256=api.sha(archive), members=len(files), network_calls=0), flush=True)


def execute(bundle, output):
    plan, contract, _ = inspect(bundle)
    if output is None:
        print('Frozen ROI plan, official source, existing engine and native media verified; no inference', flush=True)
        return
    require(sys.platform == 'linux', 'Probe execution requires the GPU instance')
    output.mkdir(parents=True, exist_ok=False)
    helper, started = api.helper_module(), time.perf_counter()
    # This direct probe has no legal engine building or fallback path.
    helper.STOP_TEXT = ('缓存不可用', '从 ONNX 构建', 'building TensorRT engine',
                        'tensorrt_built', '回退 CPU 重试', 'cpu_fallback')
    env = api.environment_for(contract['environment'])
    runtime = Path(contract['server_project']).parent
    receipt = dict(completed=False, exit_code=1, pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat(), plan_sha256=api.sha(bundle / 'plan.json'),
        runtime_contract_sha256=api.sha(bundle / 'runtime_contract.json'), engine=contract['engine'],
        onnx=contract['onnx'], cases=len(plan['cases']), videos=len(plan['videos']), preflight={})
    api.save(output / 'batch_receipt.json', receipt)
    try:
        checks = [('gpu_inventory', ['nvidia-smi', '-L']),
            ('gpu_busy', ['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])]
        for task in ('pingpang', 'basketball'):
            for script, args in (('integrity.py', ['--verify']), ('scripts/check_env.py', [])):
                checks.append((task + '_' + Path(script).stem,
                    [sys.executable, '-B', str(runtime / task / script), *args]))
        for name, cmd in checks:
            log = output / (name + '.log')
            check = helper.command(cmd, log, 120, env, cwd=runtime)
            receipt['preflight'][name] = check
            api.save(output / 'batch_receipt.json', receipt)
            require(not check['exit_code'] and not check['stop_reason'], 'Preflight failed: ' + name)
            if name == 'gpu_busy':
                require(log.read_text().strip() in ('', 'No running processes found'), 'GPU0 is occupied')
        cmd = [sys.executable, '-u', '-B', str(bundle / 'code/probe_gpu.py'),
            '--plan', str(bundle / 'plan.json'), '--runtime-contract', str(bundle / 'runtime_contract.json'),
            '--output', str(output / 'diagnostic')]
        result = helper.command(cmd, output / 'probe_console.log', 600, env, monitor_fallback=True,
                                resource_path=output / 'resources.jsonl', cwd=runtime)
        receipt['probe_process'] = result
        require(not result['exit_code'] and not result['stop_reason'], 'Probe did not complete')
        status = api.read(output / 'diagnostic/run_status.json')
        summary = api.read(output / 'diagnostic/summary.json')
        require(status['status'] == 'completed' and summary['cases'] == len(plan['cases'])
                and summary['selected_window_model_calls'] == 2*len(plan['cases'])
                and summary['warmup_model_calls'] == 1, 'Probe completeness/call count differs')
        receipt['files'] = {p.relative_to(output).as_posix(): api.sha(p)
                            for p in sorted((output / 'diagnostic').rglob('*')) if p.is_file()}
        require(receipt['files']['diagnostic/probe_results.jsonl'] == summary['result_sha256'],
                'Result checksum differs')
        api.verify_payload(bundle)
        for name in ('engine', 'onnx'):
            api.exact(contract[name]['server_path'], contract[name]['sha256'])
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--plan', type=Path, default=EXP / 'runs/plan_v001/plan.json')
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.prepare:
        require(not remaining, 'Unexpected prepare arguments')
        prepare(args.prepare.resolve(), args.plan.resolve())
    elif args.bundle_root:
        require(not remaining, 'Unexpected bundle arguments')
        if args.local_workspace:
            require(args.output is None, 'Local check cannot execute the model')
            # Load the runner from the packet, so its decoder location is sealed.
            global probe
            probe = module('roi_bundled_verify', args.bundle_root.resolve() / 'code/probe_gpu.py')
            inspect(args.bundle_root.resolve(), args.local_workspace.resolve())
            print('Local frozen packet/source/media check passed; no model or network calls', flush=True)
        else:
            execute(args.bundle_root.resolve(), args.output.resolve() if args.output else None)
    else:
        transport = module('roi_existing_transport', ROOT /
            'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py')
        transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
        sys.argv = [sys.argv[0], *remaining]
        transport.main()


if __name__ == '__main__':
    main()
