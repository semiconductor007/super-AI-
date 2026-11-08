"""Real full-video runs through the official entrypoint, compared with sealed dev outputs."""
import argparse
import os
import pathlib
import subprocess
import sys
import time

from common import check_manifest, metrics, read, recorded_run, save, sha


def main(a):
    manifest = check_manifest(a.input, 'dev')
    eligible = {v['video_id'] for v in manifest['videos']}
    if a.links:
        eligible = {v['video_id'] for v in read(a.links)['C01'] if v['new_links'] and v['added_boxes']}
    picked = {next(v['video_id'] for v in manifest['videos'] if v['cam'] == camera and v['video_id'] in eligible)
              for camera in ('main', 'switch')}
    selected = [v for v in manifest['videos'] if v['video_id'] in picked]
    input_dir = a.output / 'input'
    input_dir.mkdir()
    entries = [dict(v, path=os.path.relpath((a.input/v['path']).resolve(), input_dir)) for v in selected]
    save(input_dir/'manifest.json', {'name': 'basketball-runtime-first-main-and-switch', 'videos': entries})
    expected_frames = sum(v['n_frames'] for v in selected)
    vid = {v['video_id'] for v in selected}
    files = [a.expected, a.input/'manifest.json', a.task/'run.py', a.task/'integrity.py',
             a.task/'participant/weights/player_basketball_D1.onnx',
             a.task/'participant/weights/osnet_x0_25_basketball_v1.onnx', pathlib.Path(__file__)]
    files += list((a.task/'core').glob('*.py'))
    files += [(a.input/v['path']).resolve() for v in selected]
    if a.links:
        files.append(a.links)
    for package in ['bb_tracklet_refine_v1', 'bb_tracklet_link_v1', 'bb_detector_finetuned_v1',
                    'bb_low_recovery_v1', 'bb_bytetrack_v1', 'bb_tracker_ablation_v1', 'bb_reid_v1',
                    'bb_reid_finetuned_v1', 'bb_cluster_link_v1']:
        files += list((a.task/'participant'/package).glob('*.py')) + list((a.task/'participant'/package).glob('*.json'))
    files += list((a.task/'participant/configs').glob('*.json'))
    frozen = {str(p): sha(p) for p in files}
    command = [sys.executable, str(a.task/'run.py'), '--input', str(input_dir), '--output', str(a.output/'official'),
               '--decoder', 'cpu', '--solution', a.entry]
    save(a.output/'protocol.json', {'frozen_sources': frozen, 'command': command, 'selected_video_ids': sorted(vid),
                                  'scope': 'first eligible main/switch from existing dev; real full inference, CPU only',
                                  'selected_to_exercise_additional_link_and_gap': bool(a.links),
                                  'holdout_used': False, 'GT_read': False})
    checks = {}
    for label, cmd in [('before', [sys.executable, str(a.task/'integrity.py'), '--verify']),
                       ('official', command),
                       ('after', [sys.executable, str(a.task/'integrity.py'), '--verify'])]:
        start = time.perf_counter()
        with (a.output/f'{label}_console.txt').open('xb') as console:
            child = subprocess.Popen(cmd, cwd=a.task, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                                     stdout=console, stderr=subprocess.STDOUT)
            save(a.output/f'{label}_child.json', {'pid': child.pid, 'command': cmd})
            code = child.wait()
        checks[label] = {'pid': child.pid, 'command': cmd, 'exit_code': code, 'wall_sec': time.perf_counter()-start}
        save(a.output/'child_receipts.json', checks)
        assert code == 0, (label, code)
    status = read(a.output/'official/run_status.json')
    assert status['status'] == 'ok' and status['performance']['total_frames'] == expected_frames
    assert [(v['video_id'], v['frames']) for v in status['videos']] == [(v['video_id'], v['n_frames']) for v in selected]
    assert status['validation']['n_errors'] == status['validation']['n_warnings'] == 0
    expected = [r for r in metrics.rows(a.expected) if r['video_id'] in vid]
    actual = metrics.rows(a.output/'official/predictions.jsonl')
    assert actual == expected, 'Full model inference differs from the sealed replay on the same frames'
    assert all(sha(pathlib.Path(p)) == h for p,h in frozen.items())
    proof = {'full_inference_frames': expected_frames, 'videos': len(selected), 'output_rows': len(actual),
             'predictions_exact_to_replay': True, 'official_integrity_before_after': True, 'target_GPU_FPS_measured': False,
             'performance': status['performance'], 'solution_info': status['solution_info'],
             'prediction_sha256': sha(a.output/'official/predictions.jsonl')}
    save(a.output/'verification.json', proof)
    print(proof, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['task','input','expected','output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    p.add_argument('--entry', default='participant.bb_tracklet_refine_v1.solution:Solution')
    p.add_argument('--links', type=pathlib.Path)
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))
