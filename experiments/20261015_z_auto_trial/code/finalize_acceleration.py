"""Freeze a prepared independent acceleration version and its small deployment."""
import argparse
import ast
import hashlib
import json
import tarfile
from datetime import datetime, timezone, timedelta
from pathlib import Path


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x): p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    a = ap.parse_args()
    w = a.workspace
    e = w/'experiments/20261015_z_auto_trial'
    parent, version = e/'versions/v003', e/'versions/v004'
    lock = read(parent/'source_manifest.json')
    for rel, digest in lock['sources'].items():
        assert sha(parent/rel) == digest, rel
    assert not (version/'source_manifest.json').exists(), 'Do not overwrite a frozen manifest'
    assert sha(version/'acceleration_parent_source_manifest.json') == sha(parent/'source_manifest.json')
    for phase in ['accel_numeric_v002', 'accel_motion_v001', 'accel_lifecycle_v001']:
        assert read(e/'runs'/phase/'run_status.json')['status']=='ok', phase
    for item in read(version/'official_sources.json')['small_files']:
        path = version/item['path']
        if not path.exists():
            assert '/public_data/' in item['path']
            path = w/item['path']
        assert sha(path)==item['sha256'], item['path']
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat()
    provenance = read(version/'provenance.json')
    provenance['acceleration_v004'] = dict(created_at=stamp,
        parent_source_manifest_sha256=sha(parent/'source_manifest.json'),
        changes=['Register only confidence-eligible observations and the fixed reference',
                 'Device-only padding attention repair without Python tensor truth test',
                 'Single complete diagnostic export; omit discarded dense match export',
                 'Stage wall times, without added GPU synchronization'],
        weights_and_rules_unchanged=True, local_only_validation=True,
        fixed_cuda_validation_pending=True)
    dump(version/'provenance.json', provenance)
    sources = {}
    for path in sorted(version.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or 'public_data' in path.parts:
            continue
        if path.suffix.lower() in ['.pyc', '.zip', '.pt', '.pth', '.onnx']:
            continue
        rel = path.relative_to(version).as_posix()
        if rel=='source_manifest.json': continue
        if path.suffix=='.py': ast.parse(path.read_text(encoding='utf-8'))
        sources[rel] = sha(path)
    changed = [rel for rel, digest in lock['sources'].items() if sources.get(rel)!=digest]
    allowed = {'README.md', 'provenance.json'} | {
        'participant/pingpang/participant/z_auto_v001/'+name
        for name in ['backend_compat.py', 'engine.py', 'motion_math.py', 'solution.py']}
    assert set(changed)==allowed, changed
    manifest = dict(lock, created_at=stamp, sources=sources,
                    acceleration_parent_manifest_sha256=sha(parent/'source_manifest.json'),
                    acceleration_version='v004', changed_parent_files=changed)
    dump(version/'source_manifest.json', manifest)
    package = e/'delivery/z_auto_v004_acceleration.tar.gz'
    with tarfile.open(package, 'x:gz') as tar:
        for rel in list(sources)+['source_manifest.json', 'participant/pingpang/participant/z_auto_v001/runtime_dependencies.zip']:
            path = version/rel
            tar.add(path, arcname=path.relative_to(w).as_posix())
        for name in ['run_acceleration.py', 'check_acceleration.py', 'check_acceleration_gpu.py',
                     'analyze_acceleration.py', 'hydrate_server.py', 'frozen_scorer.py']:
            path = e/'code'/name
            ast.parse(path.read_text(encoding='utf-8'))
            tar.add(path, arcname=path.relative_to(w).as_posix())
    receipt = dict(created_at=stamp, version='v004', parent_source_manifest_sha256=sha(parent/'source_manifest.json'),
                   source_manifest_sha256=sha(version/'source_manifest.json'), sources=len(sources),
                   changed_parent_files=changed, official_files_verified=49,
                   asset_package_sha256=sha(package), asset_package_bytes=package.stat().st_size,
                   package=str(package), server_required_assets='Existing v001/v003 model checkpoints, verified by SHA',
                   server_access=False, training_runs=0, complete_GPU_inference_runs=0)
    dump(e/'analysis/acceleration_v004_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__=='__main__': main()
