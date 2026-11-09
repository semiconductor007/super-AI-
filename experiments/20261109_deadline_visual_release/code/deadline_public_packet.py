"""Prepare and transfer the small public15 deadline comparison payload."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
PREVIOUS = ROOT / 'experiments/20261109_external130_fixed_comparison/runs/packet_v001/bundle'
sys.path.insert(0, str(PREVIOUS / 'code'))
from run_deadline_public import (ARMS, BASE_ORDER, BASE_PLAN_SHA, FAST_INPUTS, FAST_INPUTS_SHA,
                                 LOCAL_PUBLIC, PUBLIC_SHA, VISUAL_SHA, VISUAL_WEIGHT, api, check_plan)


TRANSPORT = ROOT / 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
TRANSPORT_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'
FIT = ROOT / 'experiments/20261109_contact_visual_shortlist/runs/deploy_fit_v001/deployment/model.pt'
PATCH = ROOT / 'experiments/20261109_channel_speed_equivalent/channel_native_window.patch'
VISUAL_DIR = 'pingpang/participant/channel_visual_shortlist_v001'
FIXED = dict(
    server_base='/mnt/storage/experiments/20261109_deadline_visual_release/server_batches/public15_v001',
    timeout_seconds=1800,
    verify_command=['python', '-B', 'code/run_deadline_public.py', '--bundle-root', '.'],
    execute_command=['python', '-u', '-B', 'bundle/code/run_deadline_public.py', '--bundle-root', 'bundle',
                     '--output', 'runs/public15_v001'],
    status_paths=['runs/public15_v001/batch_receipt.json'],
)


def member(root, name):
    path = api.contained(root, name)
    return dict(path=name, bytes=path.stat().st_size, sha256=api.sha(path))


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def prepare(packet):
    if not packet.is_relative_to(EXP / 'runs') or packet.exists():
        raise ValueError('Use a new packet directory within the experiment runs')
    source_plan = PREVIOUS / 'runtime_plan_v001.json'
    api.exact(source_plan, BASE_PLAN_SHA)
    api.exact(FIT, VISUAL_SHA)
    plan = api.read(source_plan)
    arms = [next(row for row in plan['arms'] if row['name'] == name) for name in BASE_ORDER]
    api.verify_sources({'arms': arms}, ROOT)
    public = ROOT / LOCAL_PUBLIC
    api.exact(public / 'manifest.json', PUBLIC_SHA)
    media = [member(public, row['path']) for row in api.read(public / 'manifest.json')['videos']]
    visual_source = EXP / 'versions/v001/participant' / VISUAL_DIR
    names = sorted(path.name for path in visual_source.glob('*.py'))
    if not {'solution.py', 'runtime.py', 'shortlist.py', 'model.py', 'rgb.py'} <= set(names):
        raise ValueError('The visual candidate package is incomplete')
    for name in names:
        path = visual_source / name
        compile(path.read_bytes(), str(path), 'exec')

    bundle = packet / 'bundle'
    overlay = bundle / 'visual_overlay'
    overlay.mkdir(parents=True, exist_ok=False)
    for name in names:
        copy(visual_source / name, overlay / VISUAL_DIR / name)
    copy(FIT, overlay / VISUAL_WEIGHT)
    copy(ROOT / arms[1]['local_runtime'] / FAST_INPUTS, overlay / FAST_INPUTS)
    # The patch's original prefix is participant/pingpang. Apply only to the
    # overlay copy, then verify the exact previously tested output.
    subprocess.run(['git', 'apply', '-p2', str(PATCH)], cwd=overlay, check=True)
    patched = overlay / FAST_INPUTS
    patched.write_bytes(patched.read_bytes().replace(b'\r\n', b'\n'))
    api.exact(patched, FAST_INPUTS_SHA)
    copy(source_plan, bundle / 'source_plan.json')
    for source in (CODE / 'run_deadline_public.py', PREVIOUS / 'code/run_external130_batch.py',
                   PREVIOUS / 'code/public_heads_batch.py'):
        copy(source, bundle / 'code' / source.name)
    files = [member(overlay, path.relative_to(overlay).as_posix()) for path in sorted(overlay.rglob('*'))
             if path.is_file()]
    api.save(bundle / 'plan.json', dict(arms=arms, order=list(ARMS), media=media, engine=plan['engine'],
                                      visual_overlay=files))
    names = [p.relative_to(bundle).as_posix() for p in sorted(bundle.rglob('*')) if p.is_file()]
    api.save(bundle / 'PAYLOAD_MANIFEST.json', dict(labels_included=False, plan_sha256=api.sha(bundle / 'plan.json'),
                                                 files=[member(bundle, name) for name in names]))
    check_plan(bundle, ROOT)
    archive = packet / 'public15_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as target:
        for name in (*names, 'PAYLOAD_MANIFEST.json'):
            target.write(bundle / name, name)
    api.save(packet / 'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
                                     archive_bytes=archive.stat().st_size, archive_sha256=api.sha(archive)))
    print(f'{archive}: {archive.stat().st_size} bytes, SHA256 {api.sha(archive)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path, help='Create a new public15 packet directory')
    args, remaining = parser.parse_known_args()
    if args.prepare:
        if remaining:
            parser.error('--prepare takes only the new packet path')
        prepare(args.prepare.resolve())
        return
    api.exact(TRANSPORT, TRANSPORT_SHA)
    spec = importlib.util.spec_from_file_location('existing_deadline_transport', TRANSPORT)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    transport.EXP, transport.ROOT, transport.FIXED = EXP, ROOT, FIXED
    transport.main()


if __name__ == '__main__':
    main()
