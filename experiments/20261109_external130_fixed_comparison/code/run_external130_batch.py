"""One full inference per fixed arm on 130 original videos; no labels/scoring.

Plan-only hashes files without importing models. Execution copies verified old
runtimes into this run, then calls their unchanged official GPU-decoding runner.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys
import time
import traceback

ARM_ORDER = ['OFFICIAL', 'STATIC_FINAL', 'MASKED_TABLE', 'CHANNEL_TABLE', 'STREAM3D_TABLE_FAST']
HELPER_SHA = '237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6'
ENGINE_SHA = 'dfd9c512c85d8f7ef43fff5040187a01e098ee27c330f887b83d8768a6f4786e'
ENGINE_BYTES = 5390788


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def contained(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name or str(rel) != name:
        raise ValueError('Unsafe relative path: '+name)
    root = Path(root).resolve()
    result = (root/name).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path escapes its root')
    return result


def exact(path, digest, size=None):
    path = Path(path)
    if not path.is_file() or (size is not None and path.stat().st_size != size) or sha(path) != digest:
        raise ValueError('Frozen file missing/changed: '+str(path))


def helper_module():
    path = Path(__file__).with_name('public_heads_batch.py')
    exact(path, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('external130_process_helper', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Pose/3D preparation may build its normal engines; ball cache identity is
    # separately enforced. GPU decode falling back to CPU remains forbidden.
    module.STOP_TEXT = ('回退 CPU 重试', 'cpu_fallback')
    return module


def verify_payload(bundle):
    manifest = read(bundle/'PAYLOAD_MANIFEST.json')
    rows = manifest['files']
    names = [row['path'] for row in rows]
    if len(names) != len(set(names)) or manifest['labels_included'] is not False:
        raise ValueError('Invalid label-free payload inventory')
    for row in rows:
        exact(contained(bundle, row['path']), row['sha256'], row['bytes'])
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()}
    if actual != set(names) | {'PAYLOAD_MANIFEST.json'}:
        raise ValueError('Payload contains missing/extra files')
    return manifest


def load_plan(bundle):
    payload = verify_payload(bundle)
    plan = read(bundle/'runtime_plan_v001.json')
    exact(bundle/'runtime_plan_v001.json', payload['runtime_plan_sha256'])
    protocol = plan['protocol']
    if (plan['schema'] != 'external130_fixed_runtime.v1' or
            [a['name'] for a in plan['arms']] != ARM_ORDER or
            protocol['decoder'] != 'gpu' or protocol['visible_gpus'] != '0' or
            protocol['runs_per_arm'] != 1 or protocol['training_runs'] != 0 or
            protocol['server_scoring_runs'] != 0 or protocol['cpu_fallback_allowed'] is not False or
            plan['engine']['sha256'] != ENGINE_SHA or plan['engine']['bytes'] != ENGINE_BYTES):
        raise ValueError('Fixed five-arm runtime protocol differs')
    data = plan['data']
    exact(bundle/data['input_directory']/'manifest.json', data['manifest_sha256'])
    videos = read(bundle/data['input_directory']/'manifest.json')['videos']
    if (data['expected_video_count'] != 130 or data['expected_frame_count'] != 16126 or
            len(videos) != 130 or len(data['clips']) != 130 or
            len(set(data['video_ids'])) != 130 or
            [v['video_id'] for v in videos] != data['video_ids'] or
            [c['video_id'] for c in data['clips']] != data['video_ids'] or
            sum(v['n_frames'] for v in videos) != 16126):
        raise ValueError('External130 scope/order/frames differ')
    for video, clip in zip(videos, data['clips']):
        for key in ('width', 'height', 'n_frames'):
            if type(video[key]) is not int or video[key] <= 0:
                raise ValueError('Invalid original video dimensions/frame count')
        if any(clip[key] != video[key] for key in ('video_id', 'path', 'width', 'height', 'n_frames', 'fps')):
            raise ValueError('Original manifest metadata differs')
        exact(contained(bundle/data['input_directory'], clip['path']), clip['sha256'], clip['bytes'])
    return plan


def verify_sources(plan, workspace=None):
    count, total = 0, 0
    verified = set()
    for arm in plan['arms']:
        source = Path(workspace)/arm['local_runtime'] if workspace else Path(arm['server_runtime'])
        rows = arm['files']
        if len({r['path'] for r in rows}) != len(rows):
            raise ValueError('Duplicate runtime member')
        for row in rows:
            path = contained(source, row['path'])
            identity = (str(path), row['sha256'], row['bytes'])
            if identity not in verified:
                exact(path, row['sha256'], row['bytes'])
                verified.add(identity)
            count += 1
            total += row['bytes']
    return dict(runtime_file_references=count, runtime_bytes_with_copies=total,
                unique_source_files_verified=len(verified), all_hashes_match=True,
                source_location='local' if workspace else 'server')


def copy_runtimes(plan, runtime_root):
    destinations = {}
    for arm in plan['arms']:
        source = Path(arm['server_runtime'])
        destination = runtime_root/arm['name']/'participant'
        destination.mkdir(parents=True, exist_ok=False)
        for row in arm['files']:
            old, new = contained(source, row['path']), contained(destination, row['path'])
            exact(old, row['sha256'], row['bytes'])
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, new)
            exact(new, row['sha256'], row['bytes'])
        destinations[arm['name']] = destination
    return destinations


def environment_for(arm):
    env = dict(os.environ)
    for key in list(env):
        if key in arm['clear_environment_exact'] or any(key.startswith(p) for p in arm['clear_environment_prefixes']):
            del env[key]
    env.update(arm['environment_set'])
    return env


def arm_command(runtime, bundle, output, arm, seconds, data):
    command = [sys.executable, '-B']
    if arm['prelude']:
        command += ['-c', arm['prelude']+"; import sys,runpy; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"]
    return command + [str(runtime/'pingpang/run.py'), '--input', str(bundle/data['input_directory']),
        '--output', str(output/arm['name']), '--solution', arm['entrypoint'],
        '--decoder', 'gpu', '--timeout-sec', str(seconds)]


def validate_arm_output(folder, data):
    if int((folder/'exit_code.txt').read_text().strip()) != 0:
        raise ValueError('Arm process exit was nonzero')
    status = read(folder/'run_status.json')
    records, ids, clips = status['videos'], data['video_ids'], data['clips']
    if status['status'] != 'ok' or [r['video_id'] for r in records] != ids:
        raise ValueError('Arm did not complete all 130 videos in order')
    for record, clip in zip(records, clips):
        if record['status'] != 'ok' or record['frames'] != clip['n_frames'] or record.get('cpu_fallback', False):
            raise ValueError('Incomplete video or forbidden CPU decoder fallback')
    totals = status['totals']
    expected = dict(videos=130, ok=130, failed=0, skipped=0, cpu_fallback=0, frames=16126)
    if any(totals[k] != v for k, v in expected.items()):
        raise ValueError('Aggregate frame coverage differs')
    if (status['solution_info']['backend'] != 'tensorrt_cached' or
            status['timing']['engine_build_sec'] != 0 or status['validation']['n_errors'] != 0 or
            status['performance']['total_frames'] != 16126):
        raise ValueError('Ball cache/backend/output validation differs')
    for key in ('prepare_sec', 'infer_sec', 'total_sec'):
        value = status['timing'][key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Missing/nonfinite official timing')
    by_id, counts = {c['video_id']: c for c in clips}, Counter()
    for line in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not {'video_id', 'frame_id', 'x', 'y'} <= row.keys():
            raise ValueError('Invalid prediction schema')
        clip = by_id[row['video_id']]
        if type(row['frame_id']) is not int or not 0 <= row['frame_id'] < clip['n_frames']:
            raise ValueError('Prediction frame out of range')
        for key, bound in (('x', clip['width']), ('y', clip['height'])):
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < bound:
                raise ValueError('Prediction coordinate invalid')
        counts[row['video_id']] += 1
    number = sum(counts.values())
    if (number != totals['predictions'] or number != status['validation']['n_lines'] or
            any(counts[r['video_id']] != r['predictions'] for r in records)):
        raise ValueError('Prediction counts differ from run receipt')
    return dict(complete=True, videos=130, actual_frames=16126, predictions=number,
        schema_valid=True, predictions_sha256=sha(folder/'predictions.jsonl'),
        run_status_sha256=sha(folder/'run_status.json'), timing=status['timing'],
        performance=status['performance'], speed_scope='Real full inference with official GPU decoder; preparation and wall time separate; no hidden score claim')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--per-arm-seconds', type=int, default=900)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.per_arm_seconds != 900 or (args.execute and args.local_workspace):
        parser.error('Fixed 900-second arms; local workspace is for plan-only validation')
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    if output == bundle or bundle in output.parents:
        parser.error('Output must be outside the sealed bundle')
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = dict(schema='external130_batch.v1', completed=False, plan_validated=False,
        started_at_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        execute_requested=args.execute, model_runs_started=0, training_runs=0, scoring_runs=0,
        GT_read=False, protected33_used=False, decoder='gpu', automatic_retry=False, arms=[], checks=[])
    save(output/'batch_receipt.json', report)
    (output/'batch.pid').write_text(str(os.getpid())+'\n', encoding='ascii')
    try:
        helper, plan = helper_module(), load_plan(bundle)
        report['assets'] = verify_sources(plan, args.local_workspace)
        report['runtime_plan_sha256'] = sha(bundle/'runtime_plan_v001.json')
        data, engine = plan['data'], plan['engine']
        # Keep reusable code/weights outside runs: the existing collector only
        # downloads runs, so it will collect results without recopying weights.
        runtime_root = bundle.parent/'runtime_versions'
        report['runtime_copy_root'] = str(runtime_root)
        runtimes = {a['name']: runtime_root/a['name']/'participant' for a in plan['arms']}
        commands = {a['name']: dict(command=arm_command(runtimes[a['name']], bundle, output, a, 900, data),
            entrypoint=a['entrypoint'], runtime=str(runtimes[a['name']]), environment_set=a['environment_set'],
            clear_environment_exact=a['clear_environment_exact'], clear_environment_prefixes=a['clear_environment_prefixes'],
            prelude=a['prelude'], decoder='gpu', source_manifest_sha256=a['source_manifest_sha256']) for a in plan['arms']}
        save(output/'commands.json', commands)
        report.update(plan_validated=True, commands_sha256=sha(output/'commands.json'),
                      arm_order=ARM_ORDER, expected_videos=130, expected_frames=16126, engine=engine)
        if not args.execute:
            report['exit_code'] = 0
            return 0
        if sys.platform != 'linux':
            raise RuntimeError('Execution requires the original Linux GPU environment')
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('Batch terminated')))
        exact(Path(engine['server_path']), engine['sha256'], engine['bytes'])
        def check(command, name, runtime, env):
            log = output/'checks'/(name+'.log')
            result = helper.command(command, log, 120, env, cwd=runtime)
            report['checks'].append(dict(name=name, **result))
            save(output/'batch_receipt.json', report)
            if result['exit_code'] or result['stop_reason']:
                raise RuntimeError('Preflight failed: '+name)
            return log
        first, first_env = Path(plan['arms'][0]['server_runtime']), environment_for(plan['arms'][0])
        check(['nvidia-smi', '-L'], 'gpu_inventory', first, first_env)
        busy = check(['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
                     'gpu_busy', first, first_env).read_text(encoding='utf-8').strip()
        if busy and busy != 'No running processes found':
            raise RuntimeError('GPU0 workload exists; no inference launched')
        runtimes = copy_runtimes(plan, runtime_root)
        seen_checks = set()
        for arm in plan['arms']:
            runtime, env = runtimes[arm['name']], environment_for(arm)
            for task in ('pingpang', 'basketball'):
                check([sys.executable, '-B', str(runtime/task/'integrity.py'), '--verify'],
                      arm['name']+'_'+task+'_integrity', runtime, env)
                checker = runtime/task/'scripts/check_env.py'
                identity = (task, sha(checker))
                if identity not in seen_checks:
                    check([sys.executable, '-B', str(checker)], arm['name']+'_'+task+'_environment', runtime, env)
                    seen_checks.add(identity)
        for arm in plan['arms']:
            name, folder = arm['name'], output/arm['name']
            folder.mkdir(exist_ok=False)
            target = contained(folder/'trt_cache', engine['relative_cache_path'])
            target.parent.mkdir(parents=True)
            shutil.copyfile(engine['server_path'], target)
            exact(target, engine['sha256'], engine['bytes'])
            execution = dict(commands[name], engine_sha256=engine['sha256'],
                input_manifest_sha256=data['manifest_sha256'], official_timeout_seconds=900,
                process_timeout_seconds=930, started_at_utc=datetime.now(timezone.utc).isoformat())
            save(folder/'execution.json', execution)
            report['model_runs_started'] += 1
            save(output/'batch_receipt.json', report)
            result = helper.command(commands[name]['command'], folder/'console.log', 930,
                environment_for(arm), monitor_fallback=True, resource_path=folder/'resource_samples.jsonl', cwd=runtimes[name])
            (folder/'exit_code.txt').write_text(str(result['exit_code'])+'\n', encoding='ascii')
            entry = dict(arm=name, entrypoint=arm['entrypoint'], **result)
            report['arms'].append(entry)
            save(output/'batch_receipt.json', report)
            if result['exit_code'] or result['stop_reason']:
                raise RuntimeError('Arm failed; output retained without retry: '+name)
            entry['validation'] = validate_arm_output(folder, data)
            exact(target, engine['sha256'], engine['bytes'])
            save(folder/'output_validation.json', entry['validation'])
            save(output/'batch_receipt.json', report)
        for arm in plan['arms']:
            for row in arm['files']:
                exact(contained(runtimes[arm['name']], row['path']), row['sha256'], row['bytes'])
        verify_payload(bundle)
        report.update(completed=True, exit_code=0, post_runtime_hashes_verified=True, post_media_hashes_verified=True)
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(output/'batch_receipt.json', report)
        (output/'batch.exit_code.txt').write_text(str(report.get('exit_code', 1))+'\n', encoding='ascii')
        print(json.dumps({key: report.get(key) for key in ('completed', 'plan_validated', 'model_runs_started', 'exit_code', 'error')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
