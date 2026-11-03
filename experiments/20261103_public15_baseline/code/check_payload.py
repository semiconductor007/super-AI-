"""Stdlib-only verification of the exact public15 runtime/input payload."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

RUNTIME_SHA = '74d465cc083efbecc7ac9715468b00592db7c42533bba9cb301ad8b997e19962'
INPUT_SHA = '2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
INDEX_SHA = 'c92019b0e875ee300c4b8171833f02b050393a7a1dd612981ffc3e969faad97b'
CODE_FILES = ('package_batch.py', 'check_payload.py', 'server_transport.py', 'launch_batch.sh',
              'public15_server_batch.py', 'decode_preflight.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(path):
    require(isinstance(path, str) and path and '\\' not in path and ':' not in path, 'Invalid member path')
    value = PurePosixPath(path)
    require(not value.is_absolute() and '..' not in value.parts and '.' not in value.parts,
            'Unsafe member path')
    require(value.as_posix() == path, 'Member path is not normalized')
    return value


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify(root):
    root = Path(root).resolve()
    manifest = load(root / 'PAYLOAD_MANIFEST.json')
    require(manifest.get('schema') == 'public15-full-baseline-payload-v001', 'Unexpected payload schema')
    require(manifest.get('contains_gt_event_file') is False, 'GT must remain local')
    seen = set()
    for row in manifest['files']:
        rel = relative(row['path'])
        require(row['path'] not in seen, 'Duplicate manifest member')
        seen.add(row['path'])
        path = root / Path(*rel.parts)
        require(not path.is_symlink() and path.resolve().is_relative_to(root), 'Symlink/escaping member')
        require(path.is_file() and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                'Payload member identity differs: ' + row['path'])
    require(sha(root/'version/runtime_manifest.json') == RUNTIME_SHA, 'Runtime manifest differs')
    require(sha(root/'input/manifest.json') == INPUT_SHA, 'Official public input manifest differs')
    require(sha(root/'data/native_index.json') == INDEX_SHA, 'Public native index differs')
    runtime, inputs, index = (load(root/name) for name in
                              ('version/runtime_manifest.json', 'input/manifest.json', 'data/native_index.json'))
    require(len(runtime['files']) == 57, 'Expected the frozen 57 runtime files')
    expected = {'version/participant/' + str(relative(row['path'])) for row in runtime['files']}
    for row in runtime['files']:
        path = root/'version/participant'/row['path']
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'Runtime asset changed')
    videos = inputs['videos']
    require(len(videos) == len(index['clips']) == 15 and sum(v['n_frames'] for v in videos) == 2109,
            'Expected official public15 / 2109 frames')
    by_id = {v['video_id']: v for v in videos}
    require(len(by_id) == 15 and set(by_id) == {v['video_id'] for v in index['clips']}, 'Public video ID set differs')
    for clip in index['clips']:
        video = by_id[clip['video_id']]
        require(video['path'] == clip['path'] and video['n_frames'] == clip['frame_count'], 'Native/public identity differs')
        rel = relative(clip['path'])
        require(rel.parts[0] == 'videos' and rel.suffix == '.mp4', 'Unexpected public media path')
        path = root/'input'/clip['path']
        require(path.stat().st_size == clip['media_bytes'] and sha(path) == clip['media_sha256'], 'Public media bytes differ')
        expected.add('input/' + clip['path'])
    expected |= {'version/runtime_manifest.json', 'input/manifest.json', 'data/native_index.json',
                 'data/protocol_v001.json', 'rules/AGENTS.md'}
    expected |= {'code/' + name for name in CODE_FILES}
    require(seen == expected, 'Payload inventory differs from explicit whitelist')
    # No additional Python/metadata/input files may silently enter the runtime.
    actual = {p.relative_to(root).as_posix() for directory in ('version', 'input', 'data', 'code', 'rules')
              for p in (root/directory).rglob('*') if p.is_file() or p.is_symlink()}
    require(actual == expected, 'Unexpected file under a sealed payload subtree')
    require(not any('gt_public' in p or p.endswith('.engine') for p in seen), 'GT/engine is not part of the uploaded payload')
    return dict(verified=True, files=len(seen), runtime_files=57, public_videos=15, native_frames=2109,
                contains_gt_event_file=False, protocol_sha256=sha(root/'data/protocol_v001.json'),
                payload_manifest_sha256=sha(root/'PAYLOAD_MANIFEST.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(verify(parser.parse_args().root), ensure_ascii=False))
