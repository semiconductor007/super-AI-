"""Bounded G1/G2 native15 comparison; launch only after user power-on.

The decoder is the unchanged official CPU decoder; the original models still
need the competition GPU environment. No FPS/size conversion or 25fps admission
rule is added. --validate-only uses the standard library and runs no model,
GPU command, environment check, or decoder. This runner never reads labels.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import traceback


G1_MANIFEST_SHA = '88165a9c48a61890a80cc503cba3db39d6d0ddc4598d6c63416eb439c8264248'
G2_MANIFEST_SHA = '28b0b29aebda2526212cf15e14cfbbe8ad81867fe738cf7fa4440aa92fbee0bc'
INPUT_RECEIPT_SHA = '9bd98b0dee4252e17904db081869322df8533e663409b58134e18d534b6f0d76'
PROTOCOL_SHA = '9fe4c722d6280821fe2ad538e9703e5d76d85a6337668b55eb68519723e26ee6'
ARMS = [('G1', 'participant.generalization_geometry_v001.solution:Solution'),
        ('G2', 'participant.generalization_time_v001.solution:Solution')]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n',
                    encoding='utf8', newline='\n')


def contained(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), 'Path escapes declared root: '+str(relative))
    return path


def verify_assets(root, rows):
    require(len({r['path'] for r in rows}) == len(rows), 'Duplicate runtime path')
    for row in rows:
        path = contained(root, row['path'])
        require(path.is_file() and path.stat().st_size == row['bytes']
                and sha(path) == row['sha256'], 'Changed runtime asset: '+row['path'])


def verify_inputs(exp):
    path = exp / 'analysis/native15_input_receipt.json'
    require(sha(path) == INPUT_RECEIPT_SHA, 'Input identity receipt changed')
    frozen = read(path)
    root = exp / 'cache/native15'
    for name, key in [('manifest.json', 'manifest_sha256'), ('source_map.json', 'source_map_sha256')]:
        require(sha(root/name) == frozen[key], 'Changed '+name)
    rows = frozen['files']
    require(len(rows) == 15 and sum(r['native_frames'] for r in rows) == 3133,
            'This batch accepts exactly the preselected allowed15/3133 scope')
    for row in rows:
        path = contained(root, row['path'])
        require(path.is_file() and path.stat().st_size == row['bytes']
                and sha(path) == row['sha256'], 'Changed input: '+row['clip_id'])
    videos = read(root/'manifest.json')['videos']
    require({v['video_id'] for v in videos} == {r['clip_id'] for r in rows}, 'Manifest scope changed')
    require(len(videos) == 15 and sum(v['n_frames'] for v in videos) == 3133,
            'Manifest frame identities differ')
    return frozen, videos


def engine_inventory(root):
    return [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.engine', '.plan', '.trt')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--validate-only', action='store_true')
    options = parser.parse_args()
    require(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', options.run)), 'Unsafe run ID')
    exp = options.experiment.resolve()
    out = exp/'runs'/options.run
    out.mkdir(parents=True, exist_ok=False)
    runtime = exp/'versions/v002/participant'
    input_root = exp/'cache/native15'
    receipt = dict(schema='g2_native15_two_arm_batch.v1', status='running', pid=os.getpid(),
        started_at=now(), decoder='official_cpu', model_environment='original competition GPU',
        mode='validate_only' if options.validate_only else 'full_two_arm_inference',
        commands=[], arms=[], runtime_assets_verified=False, input_assets_verified=False,
        gpu_checks_executed=False, decoder_preflight_executed=False,
        model_runs=0, model_runs_started=0, current_arm=None,
        training_runs=0, labels_read=False, public15_used=False, protected66_used=False,
        no_fixed_25fps_admission=True, all_fps_robustness_proven=False,
        time_gate_fps_sensitivity_risk='Unchanged 80/160ms gates may change eligibility even near 25fps; this batch does not retune them.',
        formal_gpu_decode_FPS=False, competition_speed_score=None, automatic_adoption=False)
    (out/'pid.txt').write_text(str(os.getpid())+'\n', encoding='utf8')
    environment = os.environ.copy()
    cleared = [key for key in ('SOLUTION', 'PINGPANG_BACKEND', 'PINGPANG_BALL_ONNX',
               'PP_BALL_BACKEND', 'PP_BALL_CACHE', 'PP_AUX_DEVICE') if key in environment]
    for key in cleared:
        environment.pop(key)
    environment.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    receipt['cleared_override_names'] = cleared
    active = None
    exit_code = 1

    def snapshot():
        save(out/'batch_status.json', receipt)

    def call(arguments, name, cwd=runtime):
        nonlocal active
        command = dict(name=name, command=[str(x) for x in arguments],
            cwd=str(cwd), log=name+'.log', started_at=now(), status='starting', exit_code=None)
        receipt['commands'].append(command)
        snapshot()
        try:
            with (out/(name+'.log')).open('w', encoding='utf8') as log:
                active = subprocess.Popen(arguments, cwd=cwd, env=environment,
                    stdout=log, stderr=subprocess.STDOUT)
                command.update(pid=active.pid, status='running')
                snapshot()
                command['exit_code'] = active.wait()
            require(command['exit_code'] == 0, 'Failed '+name+'; retained log has the error')
            command['status'] = 'completed'
        except BaseException as error:
            if active is not None and active.poll() is None:
                active.terminate()
                try:
                    active.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    active.kill()
                    active.wait()
                command['exit_code'] = active.returncode
            command.update(status='failed', error=repr(error))
            raise
        finally:
            command['finished_at'] = now()
            active = None
            snapshot()

    previous_term = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Batch interrupted by signal '+str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    snapshot()
    try:
        require(sha(exp/'runtime_manifest_g1.json') == G1_MANIFEST_SHA, 'G1 manifest changed')
        require(sha(exp/'runtime_manifest_g2.json') == G2_MANIFEST_SHA, 'G2 manifest changed')
        require(sha(exp/'analysis/g2_protocol_v001.json') == PROTOCOL_SHA, 'G2 protocol changed')
        rows = read(exp/'runtime_manifest_g2.json')['files']
        parent = read(exp/'runtime_manifest_g1.json')['files']
        require(len(rows) == 167 and len(parent) == 162, 'Runtime scope changed')
        verify_assets(runtime, rows)
        by_path = {r['path']: r for r in rows}
        require(all(by_path.get(r['path']) == r for r in parent), 'G1 is not the unchanged parent subset')
        receipt['runtime_assets_verified'] = True
        frozen, videos = verify_inputs(exp)
        receipt['input_assets_verified'] = True
        save(out/'plan.json', dict(arms=[dict(name=n, entry=e) for n,e in ARMS],
            input_manifest_sha256=frozen['manifest_sha256'], input_clips=videos,
            decode_policy='unchanged official CPU; no resampling or FPS/size admission gate',
            timing_policy='Single-order CPU-decoder diagnostic; not controlled FPS or competition speed score',
            no_fixed_25fps_admission=True, all_fps_robustness_proven=False,
            validate_only_is_not_server_acceptance=True))
        if options.validate_only:
            receipt['status'] = 'validated_only'
            exit_code = 0
            return exit_code

        receipt['gpu_checks_executed'] = True
        call(['nvidia-smi', '-L'], 'gpu_inventory')
        call(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], 'gpu_processes')
        require(not (out/'gpu_processes.log').read_text(encoding='utf8').strip(),
                'GPU occupied; do not interrupt or duplicate teammate jobs')
        for task in ('pingpang', 'basketball'):
            call([sys.executable, str(runtime/task/'integrity.py'), '--verify'], task+'_integrity')
            call([sys.executable, str(runtime/task/'scripts/check_env.py')], task+'_environment')
        sys.path.insert(0, str(runtime/'pingpang'))
        from core.dataset import load_manifest
        from core.decoder import decode_video
        clips = load_manifest(input_root/'manifest.json')
        decoded = []
        receipt['decoder_preflight_executed'] = True
        for meta in clips:
            item = dict(video_id=meta.video_id, expected=meta.n_frames, frames=0, status='running')
            decoded.append(item)
            try:
                for fid, rgb in decode_video(meta, input_root, 'cpu'):
                    require(fid == item['frames'] and rgb.shape == (meta.height, meta.width, 3),
                            'Official CPU frame identity/geometry mismatch: '+meta.video_id)
                    item['frames'] += 1
                require(item['frames'] == meta.n_frames, 'Official CPU frame count mismatch: '+meta.video_id)
                item['status'] = 'ok'
            except BaseException as error:
                item.update(status='failed', error=repr(error))
                raise
            finally:
                save(out/'native_decode_preflight.json', decoded)
        require(len(clips) == 15 and sum(d['frames'] for d in decoded) == 3133, 'Decode scope changed')

        previous_cache = None
        for name, entry in ARMS:
            receipt['current_arm'] = dict(name=name, entry=entry, status='preparing',
                run_status=name+'/run_status.json', official_exit_code=None)
            verify_assets(runtime, rows)
            target = out/name
            target.mkdir()
            if previous_cache is not None:
                require(previous_cache.is_dir(), 'Parent TensorRT cache is absent; no silent rebuild comparison')
                shutil.copytree(previous_cache, target/'trt_cache')
            cached_before = engine_inventory(target/'trt_cache')
            receipt['current_arm']['status'] = 'running'
            receipt['model_runs_started'] += 1
            call([sys.executable, str(runtime/'pingpang/run.py'), '--input', str(input_root),
                  '--output', str(target), '--solution', entry, '--decoder', 'cpu'],
                 name+'_official_run', cwd=runtime/'pingpang')
            status = read(target/'run_status.json')
            require(status['status'] == 'ok' and status['totals']['ok'] == 15
                    and status['totals']['frames'] == 3133, 'Incomplete official run: '+name)
            cached_after = engine_inventory(target/'trt_cache')
            require(bool(cached_after), 'No TensorRT engine identity recorded: '+name)
            if name == 'G2':
                require(cached_before == receipt['arms'][0]['engines_after'], 'TRT cache was not copied exactly')
                require(cached_after == cached_before, 'G2 TRT cache identity changed')
            receipt['model_runs'] += 1
            receipt['arms'].append(dict(name=name, entry=entry, official_exit_code=0,
                status='completed',
                run_status=name+'/run_status.json', totals=status['totals'],
                timing=status.get('timing'), performance=status.get('performance'),
                predictions_sha256=sha(target/'predictions.jsonl'),
                engines_before=cached_before, engines_after=cached_after))
            previous_cache = target/'trt_cache'
            receipt['current_arm'] = None
            verify_assets(runtime, rows)
            verify_inputs(exp)
            snapshot()

        same_stream = []
        for row in frozen['files']:
            cid = row['clip_id']
            old, new = [read(out/name/'diagnostics'/(cid+'_events.json')) for name,_ in ARMS]
            contract = new.get('generalization_time_v001', {})
            require(contract.get('native_pts_count') == row['native_frames']
                    and contract.get('video_pts_index_count') == row['native_frames']
                    and contract.get('sources') == ['actual_video_pts_pyav']
                    and contract.get('fps_estimation_used') is False,
                    'G2 native time source/count not established: '+cid)
            same_stream.append(dict(video_id=cid,
                raw_detection_rows=len(old['raw_detections']),
                raw_detection_rows_exact=old['raw_detections'] == new['raw_detections'],
                table_box_prior_exact=old['e06']['prior'] == new['e06']['prior'],
                table_reference_predictions_exact=old['automatic_z']['reference_review'] ==
                                                   new['automatic_z']['reference_review']))
        save(out/'same_detection_stream.json', same_stream)
        receipt['same_ball_detection_stream'] = all(r['raw_detection_rows_exact'] for r in same_stream)
        receipt['strict_upstream_gate'] = all(r['raw_detection_rows_exact'] and r['table_box_prior_exact']
                                             and r['table_reference_predictions_exact'] for r in same_stream)
        receipt['algorithm_contribution_identifiable'] = receipt['strict_upstream_gate']
        receipt['status'] = 'completed'
        receipt['interpretation'] = ('Strict upstream gate passed; no automatic adoption or accuracy claim.'
            if receipt['strict_upstream_gate'] else
            'Both runs complete but strict upstream gate FAILED; retain outputs and do not attribute all differences to G2.')
        exit_code = 0
    except BaseException as error:
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        receipt.update(status='failed', error=repr(error))
        if receipt['current_arm'] is not None:
            failed = dict(receipt['current_arm'], status='failed', error=repr(error))
            command = next((c for c in reversed(receipt['commands'])
                            if c['name'] == failed['name']+'_official_run'), None)
            if command is not None:
                failed['official_exit_code'] = command['exit_code']
            receipt['failed_arm'] = failed
        (out/'exception.txt').write_text(traceback.format_exc(), encoding='utf8', newline='\n')
    finally:
        receipt.update(finished_at=now(), exit_code=exit_code)
        snapshot()
        (out/'exit_code.txt').write_text(str(exit_code)+'\n', encoding='utf8')
        signal.signal(signal.SIGTERM, previous_term)
        print(json.dumps(dict(output=str(out), status=receipt['status'], exit_code=exit_code,
                              model_runs=receipt['model_runs'], formal_gpu_decode_FPS=False)))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
