"""Archive actual completed acceptance evidence, preserving inputs and caches."""
import datetime
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

EXP = Path('/mnt/storage/experiments/20261017_fps_compatibility_fix')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    runs = {}
    for name in ('full_v001', 'default_joint_v001'):
        runs[name] = json.loads((EXP / 'runs' / name / 'run_status.json').read_text())
    assert runs['full_v001']['status'] == 'ok' and runs['full_v001']['exit_code'] == 0
    default = runs['default_joint_v001']
    assert len(default['completed']) == 7
    for name in default['completed']:
        assert (EXP / 'runs/default_joint_v001' / (name + '.exit_code.txt')).read_text().strip() == '0'
    controlled = None
    if default['status'] != 'ok':
        assert default['status'] == 'failed' and 'Inspect actual default output mismatch' in default['error']
        controlled_status = json.loads((EXP / 'runs/new_engine_control_v001/run_status.json').read_text())
        controlled = json.loads((EXP / 'runs/new_engine_control_v001/comparison.json').read_text())
        assert controlled_status['status'] == 'ok' and controlled_status['exit_code'] == 0
        assert controlled['same_new_engine_bytes'] and controlled['actual_default_equals_parent_same_new_engine']
    task_summary = {}
    for task in ('pingpang', 'basketball'):
        folder = EXP / 'runs/default_joint_v001/joint' / task
        s = json.loads((folder / 'run_status.json').read_text())
        assert s['status'] == 'ok' and not s['validation']['n_errors']
        assert all(v['status'] == 'ok' for v in s['videos'])
        task_summary[task] = dict(videos=len(s['videos']), performance=s['performance'], validation=s['validation'],
                                  predictions_sha256=sha(folder / 'predictions.jsonl'))
    dump(EXP / 'analysis/acceptance_summary.json', dict(official_seven_stages_exit_zero=True, tasks=task_summary,
         initial_wrapper_status=default['status'], initial_wrapper_error=default.get('error'),
         same_fresh_engine_control=controlled, original_failed_record_preserved=default['status'] == 'failed',
         actual_default_ready_for_image_upload=True, platform_image_uploaded=False, official_submission=False,
         official_hidden_score=None, public_gt_scoring_performed=False))
    package = Path('/opt/gap_v002_fps_compat_v001_20261017')
    manifest = json.loads((package / 'PACKAGE_MANIFEST.json').read_text())['files']
    active = Path('/participant')
    assert active.is_dir() and not active.is_symlink()
    for relative, row in manifest.items():
        path = active / Path(relative).relative_to('participant') if relative.startswith('participant/') else package / relative
        assert sha(path) == row['sha256'], relative
    old = Path('/opt/gap_v002_20261016')
    old_manifest = json.loads((old / 'PACKAGE_MANIFEST.json').read_text())['files']
    for relative, row in old_manifest.items():
        path = old / 'participant_before_official_diag_v001' / Path(relative).relative_to('participant') if relative.startswith('participant/') else old / relative
        assert sha(path) == row['sha256'], relative
    original = Path('/mnt/storage/experiments/20261017_official_submission_diagnostic/analysis/original_manifest.json')
    original_files = json.loads(original.read_text())['files']
    for relative, row in original_files.items():
        path = Path('/opt/official_original_before_fps_compat_v001') / Path(relative.lstrip('/')).relative_to('participant')
        assert sha(path) == row['sha256'], relative
    gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True)
    ps = subprocess.run(['ps', '-eo', 'pid,ppid,comm,etimes'], capture_output=True, text=True)
    dump(EXP / 'analysis/postflight.json', dict(checked_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        active_package_files=len(manifest), old_v002_files=len(old_manifest), passed_official_backup_files=len(original_files),
        participant_is_symlink=False, gpu=dict(rc=gpu.returncode, stdout=gpu.stdout, stderr=gpu.stderr),
        processes=dict(rc=ps.returncode, stdout=ps.stdout), instance_power_changed=False,
        platform_image_uploaded=False, official_submission=False))
    paths = []
    for base in ('analysis', 'code', 'logs', 'runs'):
        for p in sorted((EXP / base).rglob('*')):
            if (p.is_file() and 'trt_cache' not in p.parts and '__pycache__' not in p.parts
                    and 'finalization_v001' not in p.parts):
                assert p.suffix.lower() not in ('.mp4', '.pth', '.pt', '.onnx', '.engine')
                paths.append(p)
    evidence = EXP / 'delivery/server_evidence_manifest.json'
    dump(evidence, dict(files={p.relative_to(EXP).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in paths}))
    archive = EXP / 'delivery/fps_compat_acceptance_v001.tar.gz'
    with tarfile.open(archive, 'x:gz') as tar:
        for p in paths:
            tar.add(p, arcname=p.relative_to(EXP).as_posix())
        tar.add(evidence, arcname=evidence.relative_to(EXP).as_posix())
    receipt = dict(bytes=archive.stat().st_size, sha256=sha(archive), members=len(paths) + 1,
                   verified_transfer_files=len(paths), official_submission=False)
    dump(EXP / 'delivery/server_evidence_receipt.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
