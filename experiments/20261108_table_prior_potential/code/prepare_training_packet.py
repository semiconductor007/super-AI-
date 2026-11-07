"""Assemble one fixed source-held-out SSDLite job from already prepared local assets."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SOURCE_DATA = EXP/'runs/table_images_v001/samples.json'
COCO = EXP/'runs/pretrained_v001/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
COCO_SHA = 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
COMMON = ROOT/'experiments/20261108_channel_event_adaptation/runs/packet_v001/bundle/code/public_heads_batch.py'
SPLITS = ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/splits/lofo_by_video.json'
ALLOW = ROOT/'experiments/20261102_research_foundation/data/development_videos.json'
SERVER = '/mnt/storage/experiments/20261108_table_prior_potential/server_batches/training_v001'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=EXP/'runs/packet_v001')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = args.output/'bundle'
    samples = deepcopy(read(SOURCE_DATA))
    allowed = read(ALLOW)['video_ids']
    image_summary = read(EXP/'analysis/table_images_v001.json')
    if len(allowed) != 121 or sha(COCO) != COCO_SHA:
        raise ValueError('Whitelist or clean initialization differs')
    # Read only the named121 images. Re-map paths inside the package, retaining every role and label.
    images = {}
    for role in ('training_rows', 'anchor_rows'):
        for row in samples[role]:
            if row['video_id'] not in allowed:
                raise ValueError('Image outside development scope')
            source = ROOT/row['image']['path']
            if sha(source) != row['image']['sha256']:
                raise ValueError('Image identity changed')
            member = 'data/images/'+row['video_id']+'/'+source.name
            if member in images and images[member] != source:
                raise ValueError('Image package collision')
            images[member] = source
            row['image']['path'] = member
    if (len(samples['training_rows']), len(samples['anchor_rows']), len(images)) != (484, 363, 726):
        raise ValueError('Expected prepared fixed sample counts')
    save(bundle/'data/samples.json', samples)
    raw_folds = read(SPLITS)['folds']
    folds = [dict(fold_id=f'{f["fold_id"]:02d}', held_out_family=f['held_out_family'],
                  train_video_ids=f['train_video_ids'], validation_video_ids=f['held_out_video_ids']) for f in raw_folds]
    by_video = {vid:sum(r['video_id']==vid for r in samples['training_rows']) for vid in allowed}
    steps = {f['fold_id']:12*math.ceil(sum(by_video[v] for v in f['train_video_ids'])/8) for f in folds}
    steps['full121'] = 12*math.ceil(484/8)
    plan = dict(schema='table_source_training.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        data_manifest=dict(path='data/samples.json', sha256=sha(bundle/'data/samples.json')),
        image_path_base='bundle_root',
        initialization=dict(path='weights/'+COCO.name, sha256=COCO_SHA),
        seed=20261002, epochs=12, batch_size=8, lr=.0003, weight_decay=.0001, gradient_clip=10.,
        expected_video_ids=allowed, folds=folds, full_fit_id='full121',
        planned_fits=11, planned_epochs=132, planned_optimizer_steps=steps,
        model='ssdlite320_mobilenet_v3_large', classes=91, table_label=67,
        checkpoint='fixed final epoch12', source_protocol_sha256=sha(EXP/'training_protocol_v001.json'),
        source_samples_sha256=sha(SOURCE_DATA), source_splits_sha256=sha(SPLITS),
        public15_used=False, protected33_used=False, event_labels_used=False,
        estimated_minutes=[20,30], timeout_seconds=2400)
    save(bundle/'training_plan.json', plan)
    files = dict(images)
    files['weights/'+COCO.name] = COCO
    files['code/public_heads_batch.py'] = COMMON
    for name in ('train_table_source.py','server_table_training.py'):
        files['code/'+name] = EXP/'code'/name
    for member, source in files.items():
        target = bundle/member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json', dict(schema='table_training_packet.v1', files=rows))
    command = [sys.executable, '-u', '-B', str(bundle/'code/server_table_training.py'),
               '--bundle-root', str(bundle), '--output', str(args.output/'local_plan_check')]
    checked = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
    (args.output/'plan_check.log').write_text(checked.stdout+checked.stderr, encoding='utf-8')
    if checked.returncode:
        raise RuntimeError('Plan-only check failed: '+checked.stderr[-1200:])
    archive = args.output/'table_training_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for row in rows:
            z.write(bundle/row['path'], row['path'])
        z.write(bundle/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or set(z.namelist()) != {r['path'] for r in rows}|{'PAYLOAD_MANIFEST.json'}:
            raise ValueError('ZIP integrity differs')
    job = dict(server_base=SERVER, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        verify_command=['python','-B','code/server_table_training.py','--bundle-root','.',
                        '--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_table_training.py','--bundle-root','bundle',
                         '--output','runs/table_training_v001','--execute'],
        status_paths=['runs/table_training_v001/training/batch_receipt.json',
                      'runs/table_training_v001/wrapper_receipt.json'], timeout_seconds=2400)
    save(args.output/'job.json', job)
    receipt = dict(completed=True, packet=str(args.output), files=len(rows), images=len(images),
        archive_bytes=job['archive_bytes'], archive_sha256=job['archive_sha256'],
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'), training_plan_sha256=sha(bundle/'training_plan.json'),
        source_samples_sha256=sha(SOURCE_DATA), initial_weights_sha256=COCO_SHA,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
            [Path(__file__), EXP/'code/train_table_source.py', EXP/'code/server_table_training.py',
             EXP/'code/table_training_transport.py', COMMON]},
        planned_fits=11, planned_optimizer_steps=steps, training_runs=0, event_scoring_runs=0, ssh_connections=0,
        local_plan_only_exit_code=checked.returncode, model_weights_collected_by_explicit11file_allowlist=True)
    save(args.output/'receipt.json', receipt)
    save(EXP/'analysis/training_plan_v001.json', plan)
    save(EXP/'analysis/training_packet_v001.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
