"""Verify and safely unpack a sealed G1/G2 evidence archive (stdlib only).

No model, labels, network, or historical run directory is accessed. A failed
server batch can still have authentic evidence; verification is not acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import tarfile


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + str(key))
        result[key] = value
    return result


def parse_json(data):
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=unique_object)


def digest_file(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def integer(value, name):
    require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
            'Invalid nonnegative integer: ' + name)
    return value


def digest(value, name):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value),
            'Invalid SHA256: ' + name)
    return value


def relative_path(name):
    require(isinstance(name, str) and bool(name), 'Empty or non-string path')
    require('\\' not in name and not any(ord(c) < 32 for c in name),
            'Unsafe path: ' + repr(name))
    path = PurePosixPath(name)
    require(bool(path.parts) and not path.is_absolute() and path.as_posix() == name
            and not PureWindowsPath(name).drive,
            'Noncanonical or absolute path: ' + repr(name))
    require(all(part not in ('', '.', '..') and ':' not in part
                and not part.endswith((' ', '.'))
                and not PureWindowsPath(part).is_reserved()
                for part in path.parts), 'Unsafe path component: ' + repr(name))
    return path


def stream_digest(stream):
    value = hashlib.sha256()
    count = 0
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        count += len(block)
        value.update(block)
    return count, value.hexdigest()


def verified_archive(archive, receipt):
    require(archive.stat().st_size == integer(receipt['bytes'], 'receipt.bytes'),
            'Archive byte count differs from receipt')
    require(digest_file(archive) == digest(receipt['sha256'], 'receipt.sha256'),
            'Archive SHA256 differs from receipt')
    with tarfile.open(archive, 'r:gz') as handle:
        members = handle.getmembers()
        require(len(members) == integer(receipt['members'], 'receipt.members'),
                'Archive member count differs from receipt')
        indexed = {}
        for member in members:
            relative_path(member.name)
            require(member.name not in indexed, 'Duplicate archive path: ' + member.name)
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    and not member.issparse(),
                    'Archive member is not an ordinary file: ' + member.name)
            indexed[member.name] = member
        require('evidence_manifest.json' in indexed, 'Evidence manifest is missing')
        with handle.extractfile(indexed['evidence_manifest.json']) as stream:
            manifest_bytes = stream.read()
        require(hashlib.sha256(manifest_bytes).hexdigest()
                == digest(receipt['manifest_sha256'], 'receipt.manifest_sha256'),
                'Evidence manifest SHA256 differs from receipt')
        manifest = parse_json(manifest_bytes)
        require(manifest['run'] == receipt['run']
                and manifest['remote_base'] == receipt['remote_base'],
                'Manifest run identity differs from receipt')
        run = receipt['run']
        require(isinstance(run, str)
                and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', run),
                'Unsafe run identity')
        rows = manifest['files']
        require(isinstance(rows, list)
                and len(rows) == integer(receipt['file_count'], 'receipt.file_count'),
                'Manifest file count differs from receipt')
        files = {}
        for row in rows:
            name = row['path']
            relative_path(name)
            require(name != 'evidence_manifest.json' and name not in files,
                    'Duplicate or reserved manifest path: ' + name)
            files[name] = dict(bytes=integer(row['bytes'], name + '.bytes'),
                               sha256=digest(row['sha256'], name + '.sha256'))
        require(set(indexed) == set(files) | {'evidence_manifest.json'},
                'Archive paths do not exactly match the evidence manifest')
        for name, row in files.items():
            require(indexed[name].size == row['bytes'], 'Member size differs: ' + name)
            with handle.extractfile(indexed[name]) as stream:
                actual_bytes, actual_sha = stream_digest(stream)
            require(actual_bytes == row['bytes'] and actual_sha == row['sha256'],
                    'Member content differs: ' + name)
        files['evidence_manifest.json'] = dict(
            bytes=len(manifest_bytes), sha256=receipt['manifest_sha256'])
    return files


def unpack(archive, output, files):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    root = output.resolve()
    extracted = set()
    with tarfile.open(archive, 'r:gz') as handle:
        for member in handle:
            path = relative_path(member.name)
            require(member.name in files and member.name not in extracted
                    and member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    and not member.issparse()
                    and member.size == files[member.name]['bytes'],
                    'Archive changed during extraction')
            extracted.add(member.name)
            target = root.joinpath(*path.parts)
            require(target.resolve().is_relative_to(root), 'Extraction path escapes output')
            target.parent.mkdir(parents=True, exist_ok=True)
            value = hashlib.sha256()
            count = 0
            with handle.extractfile(member) as source, target.open('xb') as destination:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    count += len(block)
                    value.update(block)
                    destination.write(block)
            require(count == files[member.name]['bytes']
                    and value.hexdigest() == files[member.name]['sha256'],
                    'Archive changed during extraction: ' + member.name)
    require(extracted == set(files), 'Archive member set changed during extraction')


def batch_report(output, receipt, files):
    batch_relative = 'payload/runs/' + receipt['run']
    status_relative = batch_relative + '/batch_status.json'
    require(status_relative in files, 'Expected batch status is missing')
    batch = output.joinpath(*relative_path(batch_relative).parts)
    status = parse_json((batch / 'batch_status.json').read_bytes())
    require(status['status'] in ('completed', 'failed'), 'Batch is not in a final state')
    completed = integer(status['model_runs'], 'batch.model_runs')
    started = integer(status['model_runs_started'], 'batch.model_runs_started')
    require(completed <= started <= 2, 'Batch run counts exceed the bounded protocol')
    arms = status['arms']
    require(isinstance(arms, list) and len(arms) == completed,
            'Completed-arm records differ from model_runs')
    seen = set()
    checked_arms = []
    for arm in arms:
        name = arm['name']
        require(name in ('G1', 'G2') and name not in seen, 'Invalid or duplicate arm')
        seen.add(name)
        prediction_relative = batch_relative + '/' + name + '/predictions.jsonl'
        require(prediction_relative in files, 'Recorded arm predictions are missing: ' + name)
        actual_sha = digest_file(batch / name / 'predictions.jsonl')
        require(actual_sha == digest(arm['predictions_sha256'], name + '.predictions_sha256'),
                'Arm prediction SHA256 differs from batch status: ' + name)
        checked_arms.append(dict(name=name, official_exit_code=arm.get('official_exit_code'),
            status=arm.get('status'), totals=arm.get('totals'),
            predictions_sha256=actual_sha, predictions_verified=True))
    if status['status'] == 'completed':
        require(started == completed == 2 and [a['name'] for a in arms] == ['G1', 'G2'],
                'Completed batch lacks both ordered arms')
        require(status.get('exit_code') == 0, 'Completed batch has a nonzero exit code')
        for arm in arms:
            require(arm.get('official_exit_code') == 0
                    and arm.get('totals', {}).get('ok') == 15
                    and arm.get('totals', {}).get('frames') == 3133,
                    'Completed arm does not establish 15 clips / 3133 frames: ' + arm['name'])
    return dict(schema='g2_time2d_download_verification.v1', verification_passed=True,
        archive_sha256=receipt['sha256'], archive_bytes=receipt['bytes'],
        manifest_sha256=receipt['manifest_sha256'], payload_files_verified=receipt['file_count'],
        archive_members_verified=receipt['members'], run=receipt['run'],
        remote_base=receipt['remote_base'], extracted_path=str(output.resolve()),
        batch_path=str(batch.resolve()), batch_status=status['status'],
        batch_exit_code=status.get('exit_code'), model_runs_started=started,
        model_runs=completed, arms=checked_arms, failed_arm=status.get('failed_arm'),
        strict_upstream_gate=status.get('strict_upstream_gate'),
        algorithm_contribution_identifiable=status.get('algorithm_contribution_identifiable'),
        decoder=status.get('decoder'), training_runs=status.get('training_runs'),
        public15_used=status.get('public15_used'), protected66_used=status.get('protected66_used'),
        official_score=None, automatic_adoption=False,
        interpretation='Evidence integrity only; a verified failed batch remains failed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    options = parser.parse_args()
    try:
        require(options.archive.is_file() and options.receipt.is_file(),
                'Archive and receipt must be existing files')
        require(not options.output.exists() and not options.output.is_symlink(),
                'Use a new extraction directory')
        require(not options.report.exists() and not options.report.is_symlink(),
                'Use a new report file')
        receipt = parse_json(options.receipt.read_bytes())
        files = verified_archive(options.archive, receipt)
        unpack(options.archive, options.output, files)
        report = batch_report(options.output, receipt, files)
        options.report.parent.mkdir(parents=True, exist_ok=True)
        with options.report.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0
    except (VerificationError, OSError, ValueError, KeyError, TypeError,
            tarfile.TarError) as error:
        print(json.dumps(dict(verification_passed=False, error=str(error)),
                         ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
