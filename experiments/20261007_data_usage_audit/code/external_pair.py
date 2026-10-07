"""Frozen single external pilot: official inference, separate non-official metrics."""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def dump(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    if not a.run.replace('_', '').isalnum():
        raise ValueError('Invalid run ID')
    out = EXP / 'runs' / a.run
    out.mkdir(parents=True, exist_ok=False)
    started, timer, commands = now(), time.perf_counter(), []
    dump(out / 'run_status.json', dict(status='preflight', started_at=started, pid=os.getpid()))

    def execute(name, argv, cwd, env):
        with (out / (name + '.log')).open('w') as f:
            result = subprocess.run(argv, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        (out / (name + '.rc')).write_text(str(result.returncode) + '\n')
        commands.append(dict(name=name, argv=argv, cwd=str(cwd), solution=env.get('SOLUTION'),
                             table_contact_mode=env.get('TABLE_CONTACT_MODE'), exit_code=result.returncode))
        dump(out / 'commands.json', commands)
        if result.returncode:
            raise RuntimeError(name + ' failed; saved log')

    try:
        plan = read(EXP / 'external_plan.json')
        for category in ['runtime_source_hashes', 'fixed_base_source_hashes', 'input_hashes']:
            for rel, wanted in plan[category].items():
                if sha(ROOT / rel) != wanted:
                    raise ValueError('Frozen artifact changed: ' + rel)
        dump(out / 'identity.json', dict(plan_sha256=sha(EXP / 'external_plan.json'),
                                         runtime_source_hashes=plan['runtime_source_hashes'],
                                         fixed_base_source_hashes=plan['fixed_base_source_hashes'],
                                         input_hashes=plan['input_hashes'],
                                         git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                                         git_status=subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True)))
        env = dict(os.environ)
        env.pop('SOLUTION', None)
        env.pop('TABLE_CONTACT_MODE', None)
        official = ROOT / 'participant'
        execute('gpu_inventory', ['nvidia-smi', '-L'], official, env)
        for task in ['pingpang', 'basketball']:
            execute(task + '_integrity', [sys.executable, task + '/integrity.py', '--verify'], official, env)
            execute(task + '_environment', [sys.executable, task + '/scripts/check_env.py'], official, env)
        data = ROOT / plan['prepared_input']
        gt = [json.loads(s) for s in (data / 'landings.jsonl').read_text().splitlines()]
        manifest = read(data / 'manifest.json')['videos']
        if len(manifest) != 1 or len(gt) != 28 or manifest[0]['n_frames'] != 750:
            raise ValueError('Pilot identity/count differs')
        vid = manifest[0]['video_id']
        spec = importlib.util.spec_from_file_location('fixed_event_scorer', ROOT / plan['scorer'])
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        results = {}
        for name, module in plan['solutions'].items():
            target = out / name
            run_env = {**env, 'SOLUTION': module, 'TABLE_CONTACT_MODE': 'independent_wrists'}
            execute(name, [sys.executable, 'pingpang/run.py', '--input', str(data), '--output', str(target),
                           '--solution', module, '--decoder', 'gpu', '--timeout-sec', '7200'], official, run_env)
            status = read(target / 'run_status.json')
            totals = status['totals']
            if (status['status'] != 'ok' or totals['frames'] != 750 or totals['ok'] != 1
                    or totals['failed'] or totals['skipped'] or totals['cpu_fallback']
                    or status['validation']['n_errors'] or {v['video_id'] for v in status['videos']} != {vid}):
                raise ValueError('Incomplete/invalid full external run ' + name)
            pred = [dict(json.loads(s), _line=i + 1) for i, s in enumerate((target / 'predictions.jsonl').read_text().splitlines())]
            spatial = scorer.score_events(pred, gt)
            adjacency = [[i for i, g in enumerate(gt) if abs(p['frame_id'] - g['frame_id']) <= 1] for p in pred]
            matches = scorer.maximum_matching(adjacency, len(gt))
            timing_only = scorer.prf(len(matches), len(pred) - len(matches), len(gt) - len(matches))
            results[name] = dict(module=module, primary_supplied_gt_spatiotemporal=spatial,
                                  timing_only_diagnostic=timing_only, timing=status['timing'],
                                  performance=status['performance'], validation=status['validation'],
                                  end_to_end_fps_including_prepare=750 / status['timing']['total_sec'])
            dump(target / 'external_metrics.json', results[name])
        dump(out / 'comparison.json', dict(results=results,
            primary_f1_difference=results['candidate']['primary_supplied_gt_spatiotemporal']['f1'] - results['control']['primary_supplied_gt_spatiotemporal']['f1'],
            production_adopted=False, official_leaderboard_score=False,
            independent_of_recorded_rank_rule_development=True, unrecorded_team_use='UNKNOWN', pretrained_data_overlap='UNKNOWN',
            interpretation='Single external pilot against supplied annotations; no final adoption or hidden-test claim; equal/zero TP is not proof of improvement.',
            annotation_scope=plan['annotation_scope']))
        dump(out / 'run_status.json', dict(status='ok', exit_code=0, started_at=started, finished_at=now(),
                                          elapsed_seconds=time.perf_counter() - timer,
                                          comparison_sha256=sha(out / 'comparison.json'), production_adopted=False))
    except Exception as exc:
        dump(out / 'run_status.json', dict(status='failed', exit_code=1, started_at=started, finished_at=now(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
