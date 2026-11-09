"""Seal a trained checkpoint and reuse the established evaluation transport."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

from prepare_capture_packet import CODE, PREVIOUS, WORKSPACE, save, sha
from run_frozen_pair import BASE_MODEL_SHA


EXP = CODE.parent
BASE = '/mnt/storage/experiments/20261109_channel_external_retrain/server_batches/evaluation_v001'
SPLIT_SHA = '21c391aa4db5c11584793e48247012e3899649df34f0d2785a4a9aea81cdbcbf'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fixed(model_sha, scope_sha):
    def arguments(prefix):
        return ['--model', prefix+'model.pt', '--model-sha256', model_sha,
                '--scope', prefix+'scope.json', '--scope-sha256', scope_sha,
                '--protocol', prefix+'protocol_v001.json']

    return dict(server_base=BASE, timeout_seconds=4800,
                verify_command=['python', '-B', 'code/run_frozen_pair.py', *arguments(''), '--check'],
                execute_command=['python', '-u', '-B', 'bundle/code/run_frozen_pair.py',
                                 *arguments('bundle/'), '--output', 'runs/evaluation_v001'],
                status_paths=['runs/evaluation_v001/evaluation_seal.json'])


def prepare(fit, capture_run, output):
    receipt, status = read(fit / 'training_receipt.json'), read(fit / 'run_status.json')
    model = fit / 'fit/model.pt'
    model_sha = sha(model)
    if (status['state'] != 'completed' or status['exit_code'] != 0 or
            receipt['optimizer_steps'] != 1520 or receipt['control']['model_sha256'] != BASE_MODEL_SHA or
            model_sha != receipt['model_sha256'] or receipt['protected33_used'] or receipt['public15_used']):
        raise ValueError('Training receipt does not match the fixed A/B plan')
    split = EXP / 'data/external_split_v001.json'
    if sha(split) != SPLIT_SHA or not output.is_relative_to(EXP / 'runs'):
        raise ValueError('Unexpected split or output location')
    bundle = output / 'bundle'
    (bundle / 'code').mkdir(parents=True, exist_ok=False)
    shutil.copyfile(model, bundle / 'model.pt')
    shutil.copyfile(CODE / 'run_frozen_pair.py', bundle / 'code/run_frozen_pair.py')
    shutil.copyfile(EXP / 'protocol_v001.json', bundle / 'protocol_v001.json')
    fields = ('video_id', 'group', 'role', 'media_sha256', 'frame_count', 'width', 'height')
    scope = bundle / 'scope.json'
    members = [{k: r[k] for k in fields} for r in read(split)['videos'] if r['role'] == 'heldout']
    missing = {r['video_id'] for r in read(capture_run/'run_status.json')['videos']
               if r['status'] == 'failed' and r['failure_stage'] == 'decode'}
    media = PREVIOUS / 'runs/packet_v001/bundle/input/external130'
    media_paths = {r['video_id']: r['path'] for r in read(media/'manifest.json')['videos']}
    bundled = []
    for member in members:
        if member['video_id'] not in missing:
            continue
        rel = media_paths[member['video_id']]
        source, target = media / rel, bundle / 'media_fallback' / rel
        if sha(source) != member['media_sha256']:
            raise ValueError('Fallback media differs from frozen split: ' + rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        bundled.append(member['video_id'])
    save(scope, dict(split_sha256=SPLIT_SHA, training_receipt_sha256=sha(fit/'training_receipt.json'),
                     videos=members, bundled_media_ids=bundled))
    files = sorted(p for p in bundle.rglob('*') if p.is_file())
    manifest = bundle / 'PAYLOAD_MANIFEST.json'
    save(manifest, dict(labels_included=False, files=[dict(path=p.relative_to(bundle).as_posix(),
         bytes=p.stat().st_size, sha256=sha(p)) for p in files]))
    archive = output / 'evaluation_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as stream:
        for p in files + [manifest]:
            stream.write(p, p.relative_to(bundle).as_posix())
    save(output / 'job.json', dict(fixed(model_sha, sha(scope)),
        archive_local_path=archive.relative_to(WORKSPACE).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive)))
    print(f'Sealed evaluation packet {sha(archive)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path, help='Completed local dense fit directory')
    parser.add_argument('--capture-run', type=Path, help='Collected external capture run for missing-media evidence')
    parser.add_argument('--output', type=Path, help='New packet directory for --prepare')
    parser.add_argument('--packet', type=Path, help='Prepared packet for transport')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        if args.output is None or args.capture_run is None or args.packet is not None or args.check:
            parser.error('--prepare requires --output and --capture-run')
        prepare(args.prepare.resolve(), args.capture_run.resolve(), args.output.resolve())
        return
    if args.packet is None or args.output is not None or args.capture_run is not None:
        parser.error('Provide --packet for transport')
    path = WORKSPACE / 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
    if sha(path) != TRANSPORT_SHA:
        raise ValueError('Established transport changed')
    spec = importlib.util.spec_from_file_location('dense_pair_transport', path)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    bundle = args.packet / 'bundle'
    transport.EXP, transport.ROOT = EXP, WORKSPACE
    transport.FIXED = fixed(sha(bundle / 'model.pt'), sha(bundle / 'scope.json'))
    transport.main()


if __name__ == '__main__':
    main()
