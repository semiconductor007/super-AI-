"""Frozen three-arm full inference on identical existing external/public input."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash(f)


def _hash(f):
    digest = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(run, plan):
    scorer = load_module('foundation_scorer', ROOT / plan['scorer'])
    metrics = load_module('foundation_metrics', ROOT / plan['external_metrics'])
    result = dict(arms={}, production_adopted=False, official_score=False, training_runs=0,
                  inference_runs=6, scope='External six previously evaluated; public15 previously used for development. No new blind validation.')
    for arm, solution in plan['solutions'].items():
        external = run / (arm + '_external')
        public = run / (arm + '_public')
        status = read(external / 'run_status.json')
        manifest = read(ROOT / plan['external_input'] / 'manifest.json')['videos']
        gt = [dict(json.loads(s), _line=i+1) for i, s in enumerate((ROOT / plan['external_input'] / 'landings.jsonl').read_text().splitlines())]
        pred = [dict(json.loads(s), _line=i+1) for i, s in enumerate((external / 'predictions.jsonl').read_text().splitlines())]
        by_video = [dict(video_id=v['video_id'], **metrics.score_video(
            [p for p in pred if p['video_id'] == v['video_id']], [g for g in gt if g['video_id'] == v['video_id']], scorer)) for v in manifest]
        pub = scorer.evaluate(ROOT / plan['public_input'] / 'manifest.json', ROOT / plan['public_input'] / 'gt_public.jsonl',
                              public / 'predictions.jsonl', public / 'run_status.json')
        dump(public / 'public_score.json', pub)
        result['arms'][arm] = dict(solution=solution, external=dict(by_video=by_video, aggregate=metrics.aggregate(by_video),
            timing=status['timing'], performance=status['performance'], validation=status['validation']), public=pub)
    control = result['arms']['trained_with_ours']['external']
    hybrid = result['arms']['official_with_ours']['external']
    deltas = {}
    for name in ('primary_known_coordinate_gt', 'unmasked_sensitivity', 'timing_all_gt'):
        deltas[name] = {key: hybrid['aggregate'][name][key] - control['aggregate'][name][key] for key in ('micro_f1', 'macro_f1', 'tp', 'fp', 'fn')}
    per_video = [dict(video_id=h['video_id'], difference=h['primary_known_coordinate_gt']['f1']-c['primary_known_coordinate_gt']['f1'])
                 for c,h in zip(control['by_video'], hybrid['by_video'])]
    primary = deltas['primary_known_coordinate_gt']
    gate = primary['micro_f1'] > 0 and primary['macro_f1'] >= 0 and min(r['difference'] for r in per_video) >= -0.05
    gate = gate and deltas['unmasked_sensitivity']['micro_f1'] >= 0 and min(control['performance']['infer_fps'],hybrid['performance']['infer_fps']) >= 50
    result.update(official_with_ours_minus_trained_with_ours=deltas, per_video_differences=per_video,
                  supports_further_hybrid_validation=gate,
                  decision='Further validation only if fixed gate passes; no default switch, no hidden-score claim',
                  detector_scope='Weights, runtime, preprocessing, decoding and native boundary policy together; not weights-only causality')
    dump(run / 'comparison.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--protocol', default='protocol.json')
    args = ap.parse_args()
    if not args.run.replace('_', '').isalnum():
        raise ValueError('Invalid run identifier')
    if args.protocol not in ('protocol.json', 'protocol_v2.json'):
        raise ValueError('Unknown frozen protocol version')
    protocol_path = EXP / args.protocol
    plan = read(protocol_path)
    run = EXP / 'runs' / args.run
    if args.analyze_only:
        evaluate(run, plan)
        return
    run.mkdir(parents=True, exist_ok=False)
    start, timer = now(), time.perf_counter()
    commands = []
    env = dict(os.environ)
    for key in ('SOLUTION', 'TABLE_CONTACT_MODE', 'BLURBALL_BOUNCE_MODE', 'OFFICIAL_FOUNDATION_CACHE'):
        env.pop(key, None)
    def state(stage):
        dump(run / 'run_status.json', dict(status='running', stage=stage, started_at=start, pid=os.getpid()))
    def check_frozen():
        for rel, expected in plan['source_hashes'].items():
            if sha(ROOT / rel) != expected:
                raise ValueError('Frozen source/weight changed: ' + rel)
        for rel, expected in plan['actual_server_input_hashes'].items():
            if sha(ROOT / rel) != expected:
                raise ValueError('Input differs from pinned server bytes: ' + rel)
    def execute(name, command, cwd, execution_env):
        state(name)
        with (run / (name + '.log')).open('w') as f:
            process = subprocess.Popen(command, cwd=cwd, env=execution_env, stdout=f, stderr=subprocess.STDOUT)
            dump(run / 'active_child.json', dict(stage=name, pid=process.pid, command=command, cwd=str(cwd)))
            rc = process.wait()
        (run / (name + '.rc')).write_text(str(rc) + '\n')
        commands.append(dict(stage=name, argv=command, cwd=str(cwd), exit_code=rc))
        dump(run / 'commands.json', commands)
        if rc:
            raise RuntimeError(name + ' failed; preserved output')
    try:
        state('frozen_input_verification')
        check_frozen()
        official = ROOT / 'participant'
        execute('gpu_inventory', ['nvidia-smi', '-L'], official, env)
        execute('gpu_identity', ['nvidia-smi', '--query-gpu=uuid,name,memory.total', '--format=csv,noheader'], official, env)
        for task in ('pingpang','basketball'):
            execute(task+'_integrity', [sys.executable, task+'/integrity.py', '--verify'], official, env)
            execute(task+'_environment', [sys.executable, task+'/scripts/check_env.py'], official, env)
        dump(run / 'identity.json', dict(verified_at=now(), protocol_file=args.protocol, protocol_sha256=sha(protocol_path),
            source_hashes=plan['source_hashes'], actual_input_hashes=plan['actual_server_input_hashes'],
            git_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','-C',str(ROOT),'status','--short'],text=True),
            execution_order=plan['execution_order'], all_conditions_on_this_allocation=True))
        cache = run / 'official_native_external/trt_cache'
        for name in plan['execution_order']:
            arm, dataset = name.rsplit('_', 1)
            module = plan['solutions'][arm]
            output = run / name
            if name == 'official_native_public':
                # Exact original prepare() still chooses output/trt_cache.
                output.mkdir()
                (output / 'trt_cache').symlink_to(cache, target_is_directory=True)
            execution_env = dict(env)
            if arm != 'official_native':
                execution_env['TABLE_CONTACT_MODE'] = 'independent_wrists'
            if arm == 'official_with_ours':
                execution_env['OFFICIAL_FOUNDATION_CACHE'] = str(cache)
            execute(name, [sys.executable, 'pingpang/run.py', '--input', str(ROOT/plan[dataset+'_input']),
                '--output', str(output), '--solution', module, '--decoder', 'gpu', '--timeout-sec', '7200'], official, execution_env)
            status = read(output / 'run_status.json')
            manifest = read(ROOT/plan[dataset+'_input']/'manifest.json')['videos']
            totals = status['totals']
            if not (status['status']=='ok' and totals['ok']==len(manifest) and totals['frames']==sum(v['n_frames'] for v in manifest)
                    and not (totals['failed'] or totals['skipped'] or totals['cpu_fallback'] or status['validation']['n_errors'])):
                raise RuntimeError('Incomplete/invalid full inference: ' + name)
        state('final_identity_and_cpu_scoring')
        check_frozen()
        dump(run / 'engine_hashes.json', {str(p.relative_to(run)):sha(p) for p in cache.rglob('*.engine')})
        evaluate(run, plan)
        dump(run / 'run_status.json', dict(status='ok', started_at=start, finished_at=now(), elapsed_seconds=time.perf_counter()-timer,
            exit_code=0, inference_runs=6, training_runs=0, comparison_sha256=sha(run/'comparison.json')))
    except Exception as error:
        dump(run / 'run_status.json', dict(status='failed', started_at=start, finished_at=now(), exit_code=1, error=repr(error),
                                         completed_commands=commands))
        raise


if __name__ == '__main__':
    main()
