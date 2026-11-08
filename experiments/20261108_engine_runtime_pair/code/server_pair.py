"""One fixed OLD/NEW engine pair, followed by 16 same-input probe forwards."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback

import release_checks as checks

ALIAS = 'participant.engine_input_probe_v001:Solution'
checks.ALIAS = ALIAS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--local-base', type=Path)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    if args.execute and args.local_base:
        raise ValueError('Local base override is plan-only')
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(schema='engine_runtime_pair.v1', started_at=checks.now(), completed=False,
                   plan_validated=False, model_runs_started=0, probe_forwards_completed=0,
                   commands=[], runs=[], status='checking_plan', training_runs=0, scoring_runs=0,
                   protected33_used=False)

    def save():
        checks.write_json(output/'batch_receipt.json', receipt)

    def command(name, argv, cwd, timeout=120, model_run=False):
        return checks.run_command(name, argv, cwd, output, receipt, save, timeout, model_run)

    def snapshot(name, project):
        return command(name, ['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.draw',
                              '--format=csv'], project, 30)

    save()
    code = 1
    try:
        receipt['payload'], _ = checks.verify_payload(bundle)
        plan = checks.read_json(bundle/'plan.json')
        base = args.local_base.resolve() if args.local_base else Path(plan['base_bundle'])
        if checks.digest(base/'PAYLOAD_MANIFEST.json') != plan['base_manifest_sha256']:
            raise ValueError('Frozen base manifest differs')
        receipt['base'], base_members = checks.verify_payload(base)
        input_root, videos = checks.input_spec(base, 'pingpang', base_members)
        engines = {name: Path(row['path']) for name, row in plan['engines'].items()}
        if not args.local_base:
            for name, path in engines.items():
                if path.stat().st_size != plan['engines'][name]['bytes'] or checks.digest(path) != plan['engines'][name]['sha256']:
                    raise ValueError('Fixed engine changed: '+name)
        receipt.update(plan_validated=True, status='plan_validated', plan=plan,
                       local_external_engines_deferred=bool(args.local_base))
        save()
        if not args.execute:
            return 0
        project = output/'runtime/participant'
        shutil.copytree(base/'participant', project,
                        ignore=shutil.ignore_patterns('public_data', '__pycache__', '*.pyc'))
        probe_src = bundle/'participant/engine_input_probe_v001.py'
        probe_dst = project/'pingpang/participant/engine_input_probe_v001.py'
        if probe_dst.exists():
            raise FileExistsError('New probe would overwrite existing module')
        shutil.copyfile(probe_src, probe_dst)
        for row in checks.read_json(base/'runtime_manifest.json')['files']:
            rel = Path(row['path'])
            if 'public_data' not in rel.parts:
                candidate = output/'runtime'/rel
                if checks.digest(candidate) != row['sha256']:
                    raise ValueError('Copied runtime changed: '+str(rel))
        receipt['probe_source_sha256'] = checks.digest(probe_dst)
        occupied = command('gpu_idle_before', ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], project, 30)
        if occupied.strip():
            raise RuntimeError('GPU occupied; preserve job without running')
        command('gpu_inventory', ['nvidia-smi', '-L'], project, 30)
        for task in ('pingpang', 'basketball'):
            root = project/task
            command(task+'_integrity', [sys.executable, '-B', 'integrity.py', '--verify'], root)
            command(task+'_environment', [sys.executable, '-B', 'scripts/check_env.py'], root)
        command('extra_environment', [sys.executable, '-B', '-c', checks.PROBE], project)
        receipt['status'] = 'running'
        for name in ('OLD', 'NEW'):
            snapshot(name+'_gpu_before', project)
            destination = output/'runs'/name
            target = destination/'trt_cache'/plan['cache_relative_path']
            target.parent.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(engines[name], target)
            command(name, [sys.executable, '-u', '-B', bundle/'code/pair_worker.py',
                          '--run-task', project/'pingpang', '--input', input_root,
                          '--output', destination], project/'pingpang', 300, True)
            result = checks.validate_run(destination, videos, 'pingpang', 'tensorrt_cached')
            if checks.digest(target) != plan['engines'][name]['sha256']:
                raise ValueError('Engine cache replaced unexpectedly')
            if result.get('timing', {}).get('engine_build_sec') != 0:
                raise ValueError('Unexpected engine construction')
            result['arm'] = name
            receipt['runs'].append(result)
            save()
            if not result['valid']:
                raise RuntimeError('Incomplete runtime: '+name)
            probe_dir = destination/'diagnostics/engine_input_probe_v001'
            for vid in plan['probe_centers']:
                for suffix in ('.json', '_input.npy', '_output.npy'):
                    if not (probe_dir/(vid+suffix)).is_file():
                        raise RuntimeError('Missing actual input probe: '+vid+suffix)
                evidence = checks.read_json(probe_dir/(vid+'.json'))
                if not evidence['complete'] or evidence['center_frame'] != plan['probe_centers'][vid]:
                    raise RuntimeError('Actual probe coverage differs: '+vid)
            snapshot(name+'_gpu_after', project)
        comparisons = {}
        for name in ('OLD', 'NEW'):
            for reference in ('old_reference', 'new_reference'):
                comparisons[name+'_vs_'+reference] = checks.compare_predictions(
                    output/'runs'/name/'predictions.jsonl', bundle/'reference'/(reference+'.jsonl'))
        comparisons['OLD_vs_NEW'] = checks.compare_predictions(
            output/'runs/OLD/predictions.jsonl', output/'runs/NEW/predictions.jsonl')
        checks.write_json(output/'prediction_comparisons.json', comparisons)
        receipt['comparisons'] = {k:dict(equal=v['equal'], differences=len(v['differences']))
                                   for k,v in comparisons.items()}
        command('same_tensor_probe', [sys.executable, '-u', '-B', bundle/'code/pair_worker.py',
                '--replay-task', project/'pingpang', '--probe-root', output/'runs/OLD/diagnostics/engine_input_probe_v001',
                '--old-engine', engines['OLD'], '--new-engine', engines['NEW'],
                '--output', output/'same_tensor'], project/'pingpang', 120)
        replay = checks.read_json(output/'same_tensor/result.json')
        if replay['forward_count'] != 16:
            raise RuntimeError('Same-input forward count differs')
        receipt['probe_forwards_completed'] = replay['forward_count']
        receipt['status'] = 'completed'
        receipt['completed'] = True
        code = 0
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    finally:
        receipt['finished_at'] = checks.now()
        save()
        print({key:receipt[key] for key in ('status', 'plan_validated', 'completed', 'model_runs_started', 'probe_forwards_completed')}, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
