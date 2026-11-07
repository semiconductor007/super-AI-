"""Package the one fixed refinement using the already verified development121 images."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT/'experiments/20261108_table_prior_potential'
SOURCE = OLD/'runs/packet_v001/bundle'
OLD_PAYLOAD_SHA = '22e493f6c79fc092043e2c2b829c8ae044053a0c08e6a4fd46494dbfe5a88b1f'
SERVER = '/mnt/storage/experiments/20261108_table_module_refinement/server_batches/training_v001'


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
    if sha(SOURCE/'PAYLOAD_MANIFEST.json') != OLD_PAYLOAD_SHA:
        raise ValueError('Original development-only packet changed')
    checks = read(EXP/'analysis/training_checks_v001.json')
    if checks.get('passed') is not True:
        raise ValueError('Local training interface checks not complete')
    spec = importlib.util.spec_from_file_location('refinement_recipe', EXP/'code/train_table_refined.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    protocol = read(EXP/'protocol_v001.json')
    if protocol['refinement'] != trainer.REFINEMENT:
        raise ValueError('Training recipe differs from fixed protocol')
    inventory = read(SOURCE/'PAYLOAD_MANIFEST.json')
    files = {}
    for row in inventory['files']:
        if row['path'].startswith(('data/', 'weights/')):
            source = SOURCE/row['path']
            if sha(source) != row['sha256']:
                raise ValueError('Prepared training data changed: '+row['path'])
            files[row['path']] = source
    files['code/public_heads_batch.py'] = SOURCE/'code/public_heads_batch.py'
    for name in ('train_table_refined.py', 'server_table_training.py'):
        files['code/'+name] = EXP/'code'/name
    for member, source in files.items():
        target = bundle/member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    plan = deepcopy(read(SOURCE/'training_plan.json'))
    plan.update(created_utc=datetime.now(timezone.utc).isoformat(), refinement=trainer.REFINEMENT,
        source_protocol_sha256=sha(EXP/'protocol_v001.json'),
        predecessor_plan_sha256=sha(SOURCE/'training_plan.json'), planned_image_predictions=363,
        baseline_coco_repeated=False, estimated_minutes=[20,30])
    save(bundle/'training_plan.json', plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json', dict(schema='table_refinement_packet.v1', files=rows))
    cmd = [sys.executable, '-u', '-B', str(bundle/'code/server_table_training.py'),
           '--bundle-root', str(bundle), '--output', str(args.output/'local_plan_check')]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
    (args.output/'plan_check.log').write_text(result.stdout+result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Plan-only check failed: '+result.stderr[-1500:])
    archive = args.output/'table_refinement_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for row in rows:
            z.write(bundle/row['path'], row['path'])
        z.write(bundle/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() or set(z.namelist()) != {r['path'] for r in rows}|{'PAYLOAD_MANIFEST.json'}:
            raise ValueError('ZIP inventory or CRC differs')
    job = dict(server_base=SERVER, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        verify_command=['python','-B','code/server_table_training.py','--bundle-root','.',
                        '--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_table_training.py','--bundle-root','bundle',
                         '--output','runs/table_training_v001','--execute'],
        status_paths=['runs/table_training_v001/training/batch_receipt.json',
                      'runs/table_training_v001/wrapper_receipt.json'], timeout_seconds=2400)
    save(args.output/'job.json', job)
    receipt = dict(completed=True, source_data_payload_sha256=OLD_PAYLOAD_SHA,
        protocol_sha256=sha(EXP/'protocol_v001.json'), training_plan_sha256=sha(bundle/'training_plan.json'),
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'), archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size, files=len(rows), training_fits=0, event_scoring_runs=0,
        public15_used=False, protected33_used=False, ssh_connections=0, local_plan_only_exit_code=0,
        planned_fits=11, planned_epochs=132, planned_optimizer_steps=plan['planned_optimizer_steps'],
        planned_image_predictions=363, source_sha256={p.name:sha(p) for p in [Path(__file__),
            EXP/'code/train_table_refined.py', EXP/'code/server_table_training.py',
            EXP/'code/table_training_transport.py']})
    save(args.output/'receipt.json', receipt)
    save(EXP/'analysis/training_packet_v001.json', receipt)
    save(EXP/'analysis/training_plan_v001.json', plan)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
