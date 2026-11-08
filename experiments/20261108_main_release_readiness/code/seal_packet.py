"""Seal the already assembled self-contained candidate and its bounded acceptance job."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from release_transport import FIXED

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKET = EXP/'runs/packet_v001'
BUNDLE = PACKET/'bundle'
REFERENCE = ROOT/'experiments/20261108_table_module_refinement/runs/server_public_runtime_v001/collection_20261107T194045653536Z/extracted/runs/public15_abba_v001/TABLE_A/predictions.jsonl'
REFERENCE_SHA = '4991f6cd1018058c47f06c9e163bbca9992a7fe5efe64c96ee9a6bc57c8c9a37'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main():
    if (BUNDLE/'PAYLOAD_MANIFEST.json').exists():
        raise FileExistsError('Preserve the already sealed packet')
    if sha(REFERENCE) != REFERENCE_SHA:
        raise ValueError('Frozen public reference changed')
    for source, target in (
        (EXP/'code/server_acceptance.py', BUNDLE/'code/server_acceptance.py'),
        (EXP/'交付说明.md', BUNDLE/'README.md'),
        (ROOT/'AGENTS.md', BUNDLE/'rules/AGENTS.md'),
        (REFERENCE, BUNDLE/'reference/pingpang_predictions.jsonl'),
    ):
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(BUNDLE/'acceptance_plan.json', dict(
        schema='main_release_acceptance_plan.v1', candidate='MASKED_TABLE_V001',
        entrypoint='participant.release_main_v001:Solution',
        original_entrypoint='participant.table_guard_v001.masked_solution:Solution',
        official_zip_sha256='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052',
        expected_runs=[dict(name='pingpang_cold', videos=15, frames=2109, cache='empty'),
                       dict(name='pingpang_warm', videos=15, frames=2109, cache='copy_from_this_batch_cold_only'),
                       dict(name='basketball_cold', videos=2, frames=1500, cache='empty')],
        reference_sha256=REFERENCE_SHA, reference_rows=101,
        frozen_reference_source=REFERENCE.relative_to(ROOT).as_posix(),
        model_runs=3, training_runs=0, scoring_runs=0, protected33_used=False,
        formal_anchor_validated=False, default_entrypoint_changed=False,
        server_connections_at_seal=0, estimated_open_minutes=[15, 25],
        estimate_basis='Two uncached official TensorRT builds, public runtime, preflight and transfer; unmeasured estimate',
        timeout_seconds=FIXED['timeout_seconds'],
        scope='Self-contained official single-task runners in separate processes; not formal platform anchor',
        created_at_utc=datetime.now(timezone.utc).isoformat()))
    rows = [dict(path=p.relative_to(BUNDLE).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(BUNDLE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts]
    save(BUNDLE/'PAYLOAD_MANIFEST.json', dict(schema='main_release_payload.v1', files=rows))
    check = subprocess.run([sys.executable, '-B', str(BUNDLE/'code/server_acceptance.py'),
                            '--bundle-root', str(BUNDLE), '--output', str(PACKET/'plan_check_v001')],
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
    (PACKET/'plan_check.log').write_text(check.stdout+check.stderr, encoding='utf-8')
    if check.returncode:
        raise RuntimeError('Plan-only acceptance failed; see plan_check.log')
    receipt = json.loads((PACKET/'plan_check_v001/batch_receipt.json').read_text(encoding='utf-8'))
    if not receipt['plan_validated'] or receipt['model_runs_started'] != 0:
        raise ValueError('Plan check unexpectedly started inference or did not validate')
    archive = PACKET/'masked_table_release_v001.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for row in rows:
            z.write(BUNDLE/row['path'], row['path'])
        z.write(BUNDLE/'PAYLOAD_MANIFEST.json', 'PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or set(z.namelist()) != {r['path'] for r in rows} | {'PAYLOAD_MANIFEST.json'}:
            raise ValueError('Archive CRC or membership differs')
        for row in rows:
            if hashlib.sha256(z.read(row['path'])).hexdigest() != row['sha256']:
                raise ValueError('Archive member differs: '+row['path'])
    save(PACKET/'job.json', dict(FIXED, archive_local_path=archive.relative_to(ROOT).as_posix(),
                               archive_sha256=sha(archive), archive_bytes=archive.stat().st_size))
    save(EXP/'analysis/seal_receipt_v001.json', dict(
        archive_path=archive.relative_to(ROOT).as_posix(), archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size, files=len(rows),
        payload_manifest_sha256=sha(BUNDLE/'PAYLOAD_MANIFEST.json'),
        runtime_manifest_sha256=sha(BUNDLE/'runtime_manifest.json'),
        local_plan_only_exit_code=check.returncode, zip_crc_and_members_verified=True,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))},
        server_connections=0, model_runs=0, training_runs=0, scoring_runs=0))
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
                          files=len(rows), plan_only=True)))


if __name__ == '__main__':
    main()
