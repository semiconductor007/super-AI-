"""Run a same-engine comparison on the frozen official public 15 videos."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import run_external130_batch as api


PUBLIC = Path('/mnt/storage/participant/pingpang/public_data')
LOCAL_PUBLIC = 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/input'
PUBLIC_SHA = '2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
BASE_PLAN_SHA = '248da21f32d22d084af20afa822ab09ec7f78b04451bc80dfecf61aed527a425'
BASE_PLAN = 'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle/runtime_plan_v001.json'
BASE_ORDER = ('MASKED_TABLE', 'CHANNEL_TABLE')
ARMS = (*BASE_ORDER, 'VISUAL_SHORTLIST')
VISUAL_ENTRY = 'participant.channel_visual_shortlist_v001.solution:Solution'
VISUAL_WEIGHT = 'pingpang/participant/weights/channel_visual_shortlist_v001/model.pt'
VISUAL_SHA = '5cb7d622872a6ec1e26c48d15f9e573fafb59fa483dd3da4c6a1a7608c69fa5b'
FAST_INPUTS = 'pingpang/participant/channel_adaptation_v001/inputs.py'
FAST_INPUTS_SHA = 'b8ffd31367287632a4bca214e6df85b2672e1adb2602ae8acee384376cc497c1'
TIMEOUT = 300


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_input(plan, media):
    api.exact(media / 'manifest.json', PUBLIC_SHA)
    videos = api.read(media / 'manifest.json')['videos']
    require(len(videos) == 15 and sum(row['n_frames'] for row in videos) == 2109,
            'The official public15 scope changed')
    require([row['path'] for row in videos] == [row['path'] for row in plan['media']],
            'The sealed video paths differ from the manifest')
    for row in plan['media']:
        api.exact(api.contained(media, row['path']), row['sha256'], row['bytes'])
    return [(row['video_id'], row['n_frames']) for row in videos]


def check_plan(bundle, workspace=None):
    payload = api.verify_payload(bundle)
    plan_path = bundle / 'plan.json'
    api.exact(plan_path, payload['plan_sha256'])
    plan = api.read(plan_path)
    api.exact(bundle / 'source_plan.json', BASE_PLAN_SHA)
    source = api.read(bundle / 'source_plan.json')
    require([a['name'] for a in plan['arms']] == list(BASE_ORDER)
            and all(a in source['arms'] for a in plan['arms']) and plan['engine'] == source['engine'],
            'Base runtime identities differ')
    require(plan['order'] == list(ARMS), 'The public comparison order changed')
    overlay = plan['visual_overlay']
    expected_inputs = {row['path']: row['sha256'] for row in overlay}
    require(len(expected_inputs) == len(overlay)
            and expected_inputs.get(VISUAL_WEIGHT) == VISUAL_SHA
            and expected_inputs.get(FAST_INPUTS) == FAST_INPUTS_SHA,
            'Visual model or equivalent fast-path identity differs')
    for row in overlay:
        api.exact(api.contained(bundle / 'visual_overlay', row['path']), row['sha256'], row['bytes'])
    api.verify_sources(plan, workspace)
    if workspace is None:
        engine = plan['engine']
        api.exact(Path(engine['server_path']), engine['sha256'], engine['bytes'])
    expected = public_input(plan, workspace / LOCAL_PUBLIC if workspace else PUBLIC)
    return plan, expected


def validate_run(folder, expected, visual_sha=None):
    path = folder / 'run_status.json'
    status = api.read(path)
    videos = status['videos']
    require(status['status'] == 'ok' and status['validation']['n_errors'] == 0
            and [(row['video_id'], row['frames']) for row in videos] == expected
            and all(row['status'] == 'ok' and not row.get('cpu_fallback') for row in videos)
            and status['performance']['total_frames'] == sum(frames for _, frames in expected),
            'Incomplete videos or invalid prediction output')
    require(status['solution_info']['backend'] == 'tensorrt_cached'
            and status['timing']['engine_build_sec'] == 0, 'The fixed GPU engine was not used')
    if visual_sha is not None:
        model = status['solution_info']['channel_visual_shortlist']['model_sha256']
        require(model == visual_sha, 'Actual loaded visual model does not match the sealed model')
    return {name: api.sha(folder / name) for name in ('predictions.jsonl', 'run_status.json')}


def run_arm(helper, runtime, folder, arm, engine, media, manifest_sha, timeout):
    folder.mkdir()
    target = api.contained(folder / 'trt_cache', engine['relative_cache_path'])
    target.parent.mkdir(parents=True)
    shutil.copyfile(engine['server_path'], target)
    api.exact(target, engine['sha256'], engine['bytes'])
    entry = arm['entrypoint']
    command = [sys.executable, '-B', str(runtime / 'pingpang/run.py'), '--input', str(media),
               '--output', str(folder), '--solution', entry, '--decoder', 'gpu',
               '--timeout-sec', str(timeout)]
    api.save(folder / 'execution.json', dict(command=command, entrypoint=entry,
             engine_sha256=engine['sha256'], input_manifest_sha256=manifest_sha))
    result = helper.command(command, folder / 'console.log', timeout + 30, api.environment_for(arm),
                            monitor_fallback=True, resource_path=folder / 'resource_samples.jsonl', cwd=runtime)
    (folder / 'exit_code.txt').write_text(str(result['exit_code']) + '\n', encoding='ascii')
    api.exact(target, engine['sha256'], engine['bytes'])
    return dict(arm=arm['name'], entrypoint=entry, **result)


def execute(bundle, output, plan, expected, receipt, *, media=PUBLIC, manifest_sha=PUBLIC_SHA, timeout=TIMEOUT):
    helper = api.helper_module()
    base = plan['arms'][0]
    source, env = Path(base['server_runtime']), api.environment_for(base)

    def checked(cmd, name, cwd, settings):
        log = output / 'checks' / (name + '.log')
        log.parent.mkdir(exist_ok=True)
        result = helper.command(cmd, log, 120, settings, cwd=cwd)
        require(not result['exit_code'] and not result['stop_reason'], 'Preflight failed: ' + name)
        return log.read_text(encoding='utf-8').strip()

    checked(['nvidia-smi', '-L'], 'gpu_inventory', source, env)
    busy = checked(['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name',
                    '--format=csv,noheader'], 'gpu_busy', source, env)
    require(not busy or busy == 'No running processes found', 'GPU0 already has a running task')
    visual_name = 'VISUAL_SHORTLIST'
    channel = next(arm for arm in plan['arms'] if arm['name'] == 'CHANNEL_TABLE')
    runtimes_by_name = {arm['name']: arm for arm in plan['arms']}
    runtimes_by_name[visual_name] = dict(channel, name=visual_name, entrypoint=VISUAL_ENTRY)
    arm_names = plan['order']
    arms = [runtimes_by_name[name] for name in arm_names]
    runtimes = api.copy_runtimes({'arms': arms}, bundle.parent / 'runtime_versions')
    for row in plan['visual_overlay']:
        target = api.contained(runtimes[visual_name], row['path'])
        require(row['path'] == FAST_INPUTS or not target.exists(), 'Unexpected overlay conflict: ' + row['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / 'visual_overlay' / row['path'], target)
        api.exact(target, row['sha256'], row['bytes'])
    for task in ('pingpang', 'basketball'):
        checked([sys.executable, '-B', str(runtimes[arm_names[0]] / task / 'scripts/check_env.py')],
                task + '_environment', runtimes[arm_names[0]], env)
        for name in arm_names:
            checked([sys.executable, '-B', str(runtimes[name] / task / 'integrity.py'), '--verify'],
                    name + '_' + task + '_integrity', runtimes[name], env)

    engine = plan['engine']
    for arm in arms:
        name = arm['name']
        folder, runtime = output / name, runtimes[name]
        record = run_arm(helper, runtime, folder, arm, engine, media, manifest_sha, timeout)
        receipt['arms'].append(record)
        api.save(output / 'batch_receipt.json', receipt)
        require(not record['exit_code'] and not record['stop_reason'], name + ' failed')
        record['files'] = validate_run(folder, expected, VISUAL_SHA if name == visual_name else None)
        api.save(output / 'batch_receipt.json', receipt)
        print(name + ' complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', type=Path, required=True)
    parser.add_argument('--local-workspace', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and (args.local_workspace or sys.platform != 'linux'):
        parser.error('Only the Linux GPU instance can run inference')
    bundle = args.bundle_root.resolve()
    plan, expected = check_plan(bundle, args.local_workspace)
    if args.output is None:
        print('Sealed three-arm public15 plan validated; no models run', flush=True)
        return
    output = args.output.resolve()
    require(not output.is_relative_to(bundle), 'Write results outside the sealed bundle')
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(completed=False, exit_code=1, arms=[], pid=os.getpid(),
                   engine_sha256=plan['engine']['sha256'], plan_sha256=api.sha(bundle / 'plan.json'),
                   started_utc=datetime.now(timezone.utc).isoformat())
    started = time.perf_counter()
    api.save(output / 'batch_receipt.json', receipt)
    try:
        execute(bundle, output, plan, expected, receipt)
        api.verify_payload(bundle)
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter()-started, ended_utc=datetime.now(timezone.utc).isoformat())
        api.save(output / 'batch_receipt.json', receipt)
        (output / 'batch.exit_code.txt').write_text(str(receipt['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
