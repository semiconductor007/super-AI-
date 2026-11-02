"""Collect a finished, isolated G1/G2 batch without downloading TRT caches."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_new(path, value):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', args.run):
        raise ValueError('Unsafe run ID')
    base = args.base.resolve(strict=True)
    run = base / 'payload' / 'runs' / args.run
    status = read(run / 'batch_status.json')
    if status['status'] not in ('completed', 'failed'):
        raise ValueError('Batch is not finished')
    if int((base / 'launcher_exit_code.txt').read_text().strip()) != status['exit_code']:
        raise ValueError('Launcher and runner exit codes differ')

    gpu = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    processes = subprocess.run(['ps', '-eo', 'pid,etimes,stat,comm'], text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
    runtime = base / 'payload' / 'versions' / 'v002' / 'participant'
    assets = read(base / 'payload' / 'runtime_manifest_g2.json')['files']
    runtime_verified = all(
        (runtime / row['path']).is_file()
        and (runtime / row['path']).stat().st_size == row['bytes']
        and sha(runtime / row['path']) == row['sha256'] for row in assets)
    completion = dict(
        collected_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        batch_status=status['status'], batch_exit_code=status['exit_code'],
        model_runs_started=status['model_runs_started'], model_runs=status['model_runs'],
        gpu_query_exit_code=gpu.returncode, gpu_processes=gpu.stdout,
        gpu_error=gpu.stderr, gpu_idle=gpu.returncode == 0 and not gpu.stdout.strip(),
        process_names=processes.stdout, runtime_files_after_verified=runtime_verified,
        runtime_file_count=len(assets), no_instances_managed=True)
    write_new(base / 'server_completion.json', completion)

    files = []
    for path in sorted(run.rglob('*')):
        relative = path.relative_to(run)
        if any(part == 'trt_cache' for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError('Unexpected evidence symlink: ' + str(relative))
        if path.is_file():
            files.append(path)
    small = ['deployment_receipt.json', 'launch.sh', 'launcher.log', 'launcher.pid',
             'launcher_exit_code.txt', 'server_completion.json',
             'payload/packet_manifest.json', 'payload/runtime_manifest_g1.json',
             'payload/runtime_manifest_g2.json', 'payload/code/server_time2d_batch.py',
             'payload/analysis/g2_protocol_v001.json',
             'payload/analysis/g2_real_batch_protocol_v001.json',
             'payload/analysis/native15_input_receipt.json']
    files.extend(base / name for name in small)
    transport_failure = base / 'prelaunch_transport_failure.json'
    if transport_failure.exists():
        files.append(transport_failure)
    files.append(Path(__file__).resolve())
    files = sorted(set(files))
    for path in files:
        if not path.resolve().is_relative_to(base) or path.is_symlink() or not path.is_file():
            raise ValueError('Evidence must be a regular file inside the batch: ' + str(path))
    rows = [dict(path=p.relative_to(base).as_posix(), bytes=p.stat().st_size,
                 sha256=sha(p)) for p in files]
    if len({row['path'] for row in rows}) != len(rows):
        raise ValueError('Duplicate evidence path')
    manifest_path = base / 'evidence_manifest.json'
    write_new(manifest_path, dict(
        schema='g2_time2d_evidence_manifest.v1', run=args.run, remote_base=str(base),
        excluded_subtrees=['G1/trt_cache', 'G2/trt_cache'], files=rows))
    archive_path = base / 'evidence_v001.tar.gz'
    with tarfile.open(archive_path, 'x:gz', compresslevel=1) as archive:
        for path in files + [manifest_path]:
            archive.add(path, arcname=path.relative_to(base).as_posix(), recursive=False)
    receipt = dict(schema='g2_time2d_evidence_receipt.v1', run=args.run,
                   remote_base=str(base), path=archive_path.name,
                   bytes=archive_path.stat().st_size, sha256=sha(archive_path),
                   members=len(files) + 1, file_count=len(files),
                   manifest_sha256=sha(manifest_path))
    write_new(base / 'evidence_receipt.json', receipt)
    print(json.dumps(dict(receipt=receipt, completion=completion), ensure_ascii=False))


if __name__ == '__main__':
    main()
