"""Evaluate one sealed dense-weight change with the existing official runner."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback


SERVER_EXPERIMENTS = Path('/mnt/storage/experiments')
REFERENCE = SERVER_EXPERIMENTS / '20261109_external130_fixed_comparison/server_batches/external130_v001/bundle'
PAIR33 = SERVER_EXPERIMENTS / '20261108_final_pair_confirmation33/server_batches/final_pair_v001/bundle'
PUBLIC = Path('/mnt/storage/participant/pingpang/public_data')
ENTRY = 'participant.table_guard_v001.channel_solution:Solution'
DENSE = 'pingpang/participant/weights/channel_adaptation_v001/dense/model.pt'
BASE_PLAN_SHA = '248da21f32d22d084af20afa822ab09ec7f78b04451bc80dfecf61aed527a425'
BASE_MODEL_SHA = '6ca264a9638b7eb23d141dd2d789cf7df2bf842e79412baa00cb88ade4d749c7'
PUBLIC_SHA = '2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
MANIFEST33_SHA = '11e3bd94ec7aa43fb5b169c70144f73fea33d0e457e42ca789037e2d3c4b3a26'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def external_subset(old, output, split, fallback, expected_sha, api):
    source = old / 'input/external130'
    manifest = source / 'manifest.json'
    api.exact(manifest, expected_sha)
    held = {r['video_id']: r for r in split['videos'] if r['role'] == 'heldout'}
    clips = [r for r in api.read(manifest)['videos'] if r['video_id'] in held]
    require(len(clips) == len(held) and len({r['group'] for r in held.values()}) == 12,
            'External holdout scope differs')
    for clip in clips:
        item = held[clip['video_id']]
        require((clip['n_frames'], clip['width'], clip['height']) ==
                (item['frame_count'], item['width'], item['height']), 'External video metadata differs')
        source_dir = fallback if clip['video_id'] in split['bundled_media_ids'] else source
        path = api.contained(source_dir, clip['path'])
        api.exact(path, item['media_sha256'])
        dest = api.contained(output, clip['path'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        api.exact(dest, item['media_sha256'])
    api.save(output / 'manifest.json', {'videos': clips})
    return output


def validate(folder, input_dir, api, weight_sha):
    status = api.read(folder / 'run_status.json')
    clips = api.read(input_dir / 'manifest.json')['videos']
    videos, validation = status['videos'], status['validation']
    expected = [(r['video_id'], r['n_frames']) for r in clips]
    require(status['status'] == 'ok' and validation['n_errors'] == 0 and
            [(r['video_id'], r['frames']) for r in videos] == expected and
            all(r['status'] == 'ok' and not r.get('cpu_fallback') for r in videos), 'Incomplete arm')
    info = status['solution_info']
    require(info['backend'] == 'tensorrt_cached' and status['timing']['engine_build_sec'] == 0 and
            info['channel_adaptation']['head_assets']['channel_adaptation_v001/dense/model.pt'] == weight_sha,
            'Runtime backend or loaded dense checkpoint differs')
    return {name: api.sha(folder / name) for name in ('predictions.jsonl', 'run_status.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--model-sha256', required=True)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--scope-sha256', required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(REFERENCE / 'code'))
    import run_external130_batch as api

    weight = args.model.resolve()
    api.exact(weight, args.model_sha256)
    api.exact(args.scope, args.scope_sha256)
    split = api.read(args.scope)
    api.exact(REFERENCE / 'runtime_plan_v001.json', BASE_PLAN_SHA)
    old_plan = api.read(REFERENCE / 'runtime_plan_v001.json')
    [arm] = [r for r in old_plan['arms'] if r['name'] == 'CHANNEL_TABLE']
    require(arm['entrypoint'] == ENTRY and not arm['prelude'], 'Unexpected runtime entrypoint')
    [dense] = [r for r in arm['files'] if r['path'] == DENSE]
    require(dense['sha256'] == BASE_MODEL_SHA != args.model_sha256, 'Unexpected A/B weights')
    if args.check:
        api.exact(REFERENCE / 'runtime_plan_v001.json', BASE_PLAN_SHA)
        print('Sealed model, evaluation scope and source plan verified', flush=True)
        return
    require(args.output is not None, 'Provide a new evaluation output directory')
    env, helper = api.environment_for(arm), api.helper_module()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workspace = out.parent.parent / 'evaluation_workspace'
    receipt = dict(completed=False, exit_code=1, arms=[], split_sha256=split['split_sha256'],
                   protocol_sha256=api.sha(args.protocol),
                   base_runtime_plan_sha256=BASE_PLAN_SHA,
                   model_sha256={'A': BASE_MODEL_SHA, 'B': args.model_sha256},
                   engine_sha256=old_plan['engine']['sha256'])
    api.save(out / 'evaluation_seal.json', receipt)

    def check(command, name, cwd):
        logfile = out / 'checks' / (name + '.log')
        result = helper.command(command, logfile, 120, env, cwd=cwd)
        require(not result['exit_code'] and not result['stop_reason'], 'Preflight failed: ' + name)
        return logfile.read_text(encoding='utf-8').strip()

    try:
        (out / 'checks').mkdir()
        base = Path(arm['server_runtime'])
        check(['nvidia-smi', '-L'], 'gpu_inventory', base)
        busy = check(['nvidia-smi', '--id=0', '--query-compute-apps=pid,process_name',
                      '--format=csv,noheader'], 'gpu_busy', base)
        require(not busy or busy == 'No running processes found', 'GPU0 has a running task')
        workspace.mkdir(exist_ok=False)
        versions = api.copy_runtimes({'arms': [dict(arm, name=name) for name in ('A', 'B')]},
                                     workspace / 'runtime_versions')
        shutil.copyfile(weight, versions['B'] / DENSE)
        api.exact(versions['B'] / DENSE, args.model_sha256)
        for task in ('pingpang', 'basketball'):
            check([sys.executable, '-B', str(versions['A'] / task / 'integrity.py'), '--verify'],
                  task + '_integrity', versions['A'])
            check([sys.executable, '-B', str(versions['A'] / task / 'scripts/check_env.py')],
                  task + '_environment', versions['A'])
        external = external_subset(REFERENCE, workspace / 'input_external_holdout', split,
                                   args.scope.resolve().parent / 'media_fallback',
                                   old_plan['data']['manifest_sha256'], api)
        native33 = PAIR33 / 'input/native33'
        api.exact(native33 / 'manifest.json', MANIFEST33_SHA)
        media = api.read(PAIR33 / 'data_manifest.json')
        require(media['manifest_sha256'] == MANIFEST33_SHA and len(media['clips']) == 33,
                'Unexpected native33 media scope')
        for clip in media['clips']:
            api.exact(api.contained(native33, clip['path']), clip['media_sha256'], clip.get('bytes'))
        api.exact(PUBLIC / 'manifest.json', PUBLIC_SHA)
        suites = (('external_holdout', external, 'gpu', ('A','B')),
                  ('confirmation33', native33, 'cpu', ('A','B')),
                  ('public15', PUBLIC, 'gpu', ('A1','B1','B2','A2')))
        engine = old_plan['engine']
        api.exact(engine['server_path'], engine['sha256'], engine['bytes'])
        for suite, input_dir, decoder, order in suites:
            for tag in order:
                name, folder = tag[0], out / suite / tag
                folder.mkdir(parents=True)
                target = api.contained(folder / 'trt_cache', engine['relative_cache_path'])
                target.parent.mkdir(parents=True)
                shutil.copyfile(engine['server_path'], target)
                runtime = versions[name]
                command = [sys.executable, '-B', str(runtime / 'pingpang/run.py'), '--input', str(input_dir),
                           '--output', str(folder), '--solution', ENTRY, '--decoder', decoder,
                           '--timeout-sec', '600']
                result = helper.command(command, folder / 'console.log', 630, env,
                    monitor_fallback=decoder == 'gpu', resource_path=folder / 'resource_samples.jsonl', cwd=runtime)
                (folder / 'exit_code.txt').write_text(str(result['exit_code'])+'\n', encoding='ascii')
                require(not result['exit_code'] and not result['stop_reason'], f'{suite}/{tag} failed')
                api.exact(target, engine['sha256'], engine['bytes'])
                checks = validate(folder, input_dir, api, receipt['model_sha256'][name])
                receipt['arms'].append(dict(suite=suite, arm=tag, decoder=decoder, files=checks, **result))
                api.save(out / 'evaluation_seal.json', receipt)
                print(f'{suite}/{tag} complete', flush=True)
        for name, runtime in versions.items():
            for row in arm['files']:
                digest = receipt['model_sha256'][name] if row['path'] == DENSE else row['sha256']
                api.exact(runtime / row['path'], digest)
        files, exits = {}, {}
        for row in receipt['arms']:
            prefix = row['suite'] + '/' + row['arm']
            files.update({prefix + '/' + name: digest for name, digest in row['files'].items()})
            exits[prefix] = row['exit_code']
        api.save(out / 'prediction_seal.json', dict(completed=True, files=files, exit_codes=exits,
            protocol_sha256=receipt['protocol_sha256'], split_sha256=receipt['split_sha256'],
            model_sha256=receipt['model_sha256'], engine_sha256=receipt['engine_sha256']))
        receipt.update(completed=True, exit_code=0)
    except Exception:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        api.save(out / 'evaluation_seal.json', receipt)


if __name__ == '__main__':
    main()
