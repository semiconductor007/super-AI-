"""Run both fixed entries on the original held-out clips without loading GT."""
import argparse
import os
import pathlib
import subprocess
import sys
from contextlib import ExitStack

EXPERIMENTS = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / '20261108_basketball_tracklet_refine/code'))
from common import now, read, recorded_run, save, sha

OLD_ENTRY = 'participant.bb_tracklet_link_v1.solution:Solution'
NEW_ENTRY = 'participant.bb_cluster_link_v1.solution:Solution'


def execute(command, task, console):
    start = now()
    with console.open('xb') as output:
        child = subprocess.Popen(command, cwd=task, stdout=output, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        code = child.wait()
    return {'pid': child.pid, 'command': command, 'started_at': start,
            'finished_at': now(), 'exit_code': code}


def run(a):
    original = read(a.original_protocol)
    bundle = read(a.bundle_verification)
    manifest_path = a.input / 'manifest.json'
    assert sha(manifest_path) == original['original_holdout_manifest_sha256']
    manifest = read(manifest_path)
    videos = manifest['videos']
    assert manifest['name'] == 'basketball-internal-holdout'
    assert len(videos) == 8 and len({v['game'] for v in videos}) == 4
    assert all(v['n_frames'] == 750 for v in videos)
    assert bundle['entry'] == NEW_ENTRY and sha(pathlib.Path(bundle['archive'])) == bundle['archive_sha256']
    protected = bundle['manifest']['expected_framework_hashes']
    runtime = {row['path']: row['sha256'] for row in bundle['manifest']['files']}
    frozen = {manifest_path: original['original_holdout_manifest_sha256']}
    for path, digest in {**protected, **runtime}.items():
        if path.startswith('participant/basketball/'):
            frozen[a.task.parent.parent / path] = digest
    old_runtime = {p: h for p, h in original['runtime_hashes'].items()
                   if p.startswith('participant/basketball/')}
    shared = old_runtime.keys() & runtime.keys()
    assert len(shared) == 34 and all(old_runtime[p] == runtime[p] for p in shared)
    for video in videos:
        path = (a.input / video['path']).resolve()
        frozen[path] = original['input_hashes']['videos/' + path.name]
    assert all(sha(p) == h for p, h in frozen.items())
    assert not {'SOLUTION', 'INPUT_DIR', 'OUTPUT_DIR'}.intersection(os.environ)
    commands = {label: [sys.executable, str(a.task / 'run.py'), '--input', str(a.input),
                        '--output', str(a.output / label), '--decoder', 'cpu', '--solution', entry]
                for label, entry in [('D1_L2', OLD_ENTRY), ('C01', NEW_ENTRY)]}
    save(a.output / 'protocol.json', {'git_commit': a.commit, 'scope': manifest['name'],
         'videos': [v['video_id'] for v in videos], 'frames_per_variant': 6000,
         'candidate_archive_sha256': bundle['archive_sha256'], 'frozen': {str(p): h for p, h in frozen.items()},
         'historical_runtime_files_verified': len(shared),
         'historical_files_outside_this_runtime_bundle': sorted(old_runtime.keys() - shared),
         'scoring': {'GT_expected_sha256': original['original_gt_sha256'], 'IoU': 0.5},
         'commands': commands, 'local_backend': 'ONNX Runtime CPU', 'GT_read_during_inference': False,
         'threshold_tuning': False})
    integrity = [sys.executable, str(a.task / 'integrity.py'), '--verify']
    before = execute(integrity, a.task, a.output / 'integrity_before.txt')
    save(a.output / 'integrity_before.json', before)
    assert before['exit_code'] == 0
    with ExitStack() as stack:
        children = {}
        receipts = {}
        for label, command in commands.items():
            console = stack.enter_context((a.output / f'{label}_console.txt').open('xb'))
            start = now()
            child = subprocess.Popen(command, cwd=a.task, stdout=console, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONIOENCODING='utf-8'))
            children[label] = child
            receipts[label] = {'pid': child.pid, 'command': command, 'started_at': start}
        save(a.output / 'children.json', receipts)
        for label, child in children.items():
            receipts[label].update(exit_code=child.wait(), checked_at=now())
            save(a.output / 'children.json', receipts)
    after = execute(integrity, a.task, a.output / 'integrity_after.txt')
    save(a.output / 'integrity_after.json', after)
    assert after['exit_code'] == 0 and all(result['exit_code'] == 0 for result in receipts.values())
    assert all(sha(p) == h for p, h in frozen.items())
    predictions = {}
    for label in commands:
        path = a.output / label / 'predictions.jsonl'
        status = read(path.parent / 'run_status.json')
        assert status['status'] == 'ok' and status['performance']['total_frames'] == 6000
        assert [(v['video_id'], v['frames']) for v in status['videos']] == [
            (v['video_id'], v['n_frames']) for v in videos]
        assert status['validation']['n_errors'] == status['validation']['n_warnings'] == 0
        assert status['solution_info']['backend'] == 'onnxruntime_cpu'
        assert status['solution_info']['embedding_providers'] == ['CPUExecutionProvider']
        predictions[label] = {'path': str(path), 'sha256': sha(path)}
    save(a.output / 'sealed_before_GT.json', {'sealed_at': now(), 'GT_read': False, 'predictions': predictions})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['task', 'input', 'original-protocol', 'bundle-verification', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    recorded_run(args.output, lambda: run(args))
