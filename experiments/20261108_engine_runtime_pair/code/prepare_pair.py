"""Prepare a small diagnostic overlay; reuse the already uploaded immutable release."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from pair_transport import FIXED

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT/'experiments/20261108_main_release_readiness'
PACKET = EXP/'runs/packet_v001'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    base = PREVIOUS/'runs/packet_v001/bundle'
    assert sha(base/'PAYLOAD_MANIFEST.json') == '51bcd3bd16a08258eba80be525bf98ffce3aaca208e313688f6c79ca4fa5680d'
    helper = PREVIOUS/'code/server_acceptance.py'
    assert sha(helper) == 'f5af8e42cb074d98d7437d300cfc7c0ffcf9d92e1a52e0d0d1e4963260b7c779'
    bundle = PACKET/'bundle'
    bundle.mkdir(parents=True, exist_ok=False)
    files = {f'code/{n}':EXP/'code'/n for n in ('server_pair.py', 'pair_worker.py')}
    files.update({'code/release_checks.py':helper,
        'participant/engine_input_probe_v001.py':EXP/'versions/v001/participant/pingpang/participant/engine_input_probe_v001.py',
        'reference/old_reference.jsonl':base/'reference/pingpang_predictions.jsonl',
        'reference/new_reference.jsonl':PREVIOUS/'runs/server_release_acceptance_v001/collection_20261108T074536118442Z/extracted/runs/acceptance_v001/runs/pingpang_warm/predictions.jsonl',
        'rules/AGENTS.md':ROOT/'AGENTS.md'})
    expected_refs = {'old_reference':'4991f6cd1018058c47f06c9e163bbca9992a7fe5efe64c96ee9a6bc57c8c9a37',
                     'new_reference':'d30390622cf00f1db2acf7fd500971f29ce4d5f2b08e1b1880a68aff1f92ec1e'}
    for name, digest in expected_refs.items():
        assert sha(files['reference/'+name+'.jsonl']) == digest
    for name, source in files.items():
        target = bundle/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    plan = dict(schema='fixed_engine_runtime_pair.v1',
        base_bundle='/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/bundle',
        base_manifest_sha256=sha(base/'PAYLOAD_MANIFEST.json'),
        engines={
          'OLD':dict(path='/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache/8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
                     sha256='ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a',bytes=5118852),
          'NEW':dict(path='/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/runs/acceptance_v001/runs/pingpang_cold/trt_cache/8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
                     sha256='dfd9c512c85d8f7ef43fff5040187a01e098ee27c330f887b83d8768a6f4786e',bytes=5390788)},
        cache_relative_path='8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine',
        arm_order=['OLD','NEW'], solution='participant.engine_input_probe_v001:Solution',
        probe_centers=dict(v000001=1, v000019=53, v000047=27, v000085=184),
        reference_sha256=expected_refs, model_runs=2, probe_forwards=16,
        scoring_runs=0, training_runs=0, protected33_used=False, new_engine_builds=0,
        repeat_policy='One bounded batch, no automatic rerun, decoding sweep, score tuning or third complete run.',
        timing_scope='Instrumented single OLD/NEW runs; no stable speedup claim or exact subtraction of probe overhead.',
        estimated_open_minutes=[5,8], estimate_only=True)
    save(bundle/'plan.json', plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(),sha256=sha(p),bytes=p.stat().st_size)
            for p in sorted(bundle.rglob('*')) if p.is_file()]
    save(bundle/'PAYLOAD_MANIFEST.json', dict(schema='engine_pair_overlay.v1',files=rows))
    result = subprocess.run([sys.executable,'-B',str(bundle/'code/server_pair.py'),'--bundle-root',str(bundle),
                             '--local-base',str(base),'--output',str(PACKET/'plan_check_v001')],
                            capture_output=True,text=True,encoding='utf-8',errors='replace')
    (PACKET/'plan_check.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Local plan validation failed; preserve evidence')
    archive = PACKET/'engine_pair_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for row in rows:
            z.write(bundle/row['path'],row['path'])
        z.write(bundle/'PAYLOAD_MANIFEST.json','PAYLOAD_MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for row in rows:
            assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
    save(PACKET/'job.json',dict(FIXED,archive_local_path=archive.relative_to(ROOT).as_posix(),
                              archive_bytes=archive.stat().st_size,archive_sha256=sha(archive)))
    save(EXP/'analysis/packet_receipt_v001.json',dict(archive_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),payload_files=len(rows),
        payload_manifest_sha256=sha(bundle/'PAYLOAD_MANIFEST.json'),plan_sha256=sha(bundle/'plan.json'),
        local_plan_only_exit_code=result.returncode,base_payload_verified=True,external_engines_checked_locally=False,
        training_runs=0,model_runs=0,server_connections=0))
    save(EXP/'data/plan_v001.json',plan)
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),plan_only=True)))


if __name__ == '__main__':
    main()
