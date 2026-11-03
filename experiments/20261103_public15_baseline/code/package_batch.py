"""Freeze an explicit public15 payload locally; never connect or infer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

from check_payload import CODE_FILES, INDEX_SHA, INPUT_SHA, RUNTIME_SHA, load, relative, require, sha

EXP = Path(__file__).resolve().parents[1]
WORKSPACE = EXP.parents[1]
RUNTIME = WORKSPACE/'experiments/20261102_p1_time_selection/versions/pts_v001'
INPUT_PREP = WORKSPACE/'experiments/20261103_public15_baseline_prepare'
ARCHIVE = EXP/'cache/public15_payload_v001.zip'
RECEIPT = EXP/'analysis/payload_receipt_v001.json'


def sources():
    runtime_manifest = RUNTIME/'runtime_manifest.json'
    native_index = INPUT_PREP/'data/public15_native_index_v001.json'
    input_manifest = INPUT_PREP/'cache/public15/manifest.json'
    require(sha(runtime_manifest) == RUNTIME_SHA and sha(native_index) == INDEX_SHA
            and sha(input_manifest) == INPUT_SHA, 'Fixed input/runtime source identity differs')
    runtime, index, manifest = load(runtime_manifest), load(native_index), load(input_manifest)
    require(len(runtime['files']) == 57 and len(index['clips']) == len(manifest['videos']) == 15,
            'Frozen runtime/public source count differs')
    require(sum(c['frame_count'] for c in index['clips']) == 2109, 'Frozen public frame count differs')
    files = {}
    for row in runtime['files']:
        relative(row['path'])
        source = RUNTIME/'participant'/row['path']
        require(source.stat().st_size == row['bytes'] and sha(source) == row['sha256'], 'Runtime source changed')
        files['version/participant/' + row['path']] = source
    files['version/runtime_manifest.json'] = runtime_manifest
    files['input/manifest.json'] = input_manifest
    for clip in index['clips']:
        rel = relative(clip['path'])
        require(rel.parts[0] == 'videos' and rel.suffix == '.mp4', 'Unexpected public media source')
        source = INPUT_PREP/'cache/public15'/clip['path']
        require(source.stat().st_size == clip['media_bytes'] and sha(source) == clip['media_sha256'], 'Public media source changed')
        files['input/' + clip['path']] = source
    files['data/native_index.json'] = native_index
    files['data/protocol_v001.json'] = EXP/'data/protocol_v001.json'
    files['rules/AGENTS.md'] = WORKSPACE/'AGENTS.md'
    files.update({'code/' + name: EXP/'code'/name for name in CODE_FILES})
    require(all(path.is_file() for path in files.values()), 'Required runner/protocol/helper source is not ready')
    require(not any('gt_public' in name or name.endswith('.engine') for name in files), 'GT/engine excluded from server payload')
    rows = [dict(path=name, bytes=path.stat().st_size, sha256=sha(path),
                 local_source=path.relative_to(WORKSPACE).as_posix()) for name, path in sorted(files.items())]
    return files, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate local sources only, write nothing')
    args = parser.parse_args()
    files, rows = sources()
    if args.check:
        print(json.dumps(dict(prepared_only=True, verified_sources=len(rows), bytes=sum(r['bytes'] for r in rows),
                              server_connections=0, model_calls=0, writes=0)))
        return
    require(not ARCHIVE.exists() and not RECEIPT.exists(), 'Preserve existing archive/receipt; no overwrite')
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema='public15-full-baseline-payload-v001',
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    runtime_files=57, public_videos=15, native_frames=2109,
                    contains_gt_event_file=False, contains_protected_content=False, contains_engine=False,
                    protocol_sha256=sha(EXP/'data/protocol_v001.json'),
                    files=[{k: row[k] for k in ('path', 'bytes', 'sha256')} for row in rows])
    with zipfile.ZipFile(ARCHIVE, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, source in sorted(files.items()):
            archive.write(source, name)
        archive.writestr('PAYLOAD_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    with zipfile.ZipFile(ARCHIVE) as archive:
        expected = set(files) | {'PAYLOAD_MANIFEST.json'}
        require(archive.testzip() is None and len(archive.namelist()) == len(expected)
                and set(archive.namelist()) == expected, 'ZIP CRC/inventory failure')
        for row in rows:
            blob = archive.read(row['path'])
            require(len(blob) == row['bytes'] and hashlib.sha256(blob).hexdigest() == row['sha256'], 'ZIP member identity failure')
            require(sha(files[row['path']]) == row['sha256'], 'Source changed during packaging')
    receipt = dict(manifest, archive=ARCHIVE.relative_to(EXP).as_posix(), archive_bytes=ARCHIVE.stat().st_size,
                   archive_sha256=sha(ARCHIVE), crc_verified=True, member_hashes_verified=True,
                   source_files=rows, model_calls=0, server_connections=0,
                   package_script_sha256=sha(__file__))
    with RECEIPT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({key: receipt[key] for key in ('archive', 'archive_bytes', 'archive_sha256', 'protocol_sha256')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
