"""Seal G2 only after the finite local clock and lifecycle gates pass."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--clock-report', type=Path, required=True)
    p.add_argument('--lifecycle-report', type=Path, required=True)
    a = p.parse_args()
    exp = a.workspace/'experiments/20261026_pipeline_generalization_refactor'
    parent, target = [exp/f'versions/{v}/participant' for v in ('v001', 'v002')]
    manifest = exp/'runtime_manifest_g1.json'
    assert sha(manifest) == '88165a9c48a61890a80cc503cba3db39d6d0ddc4598d6c63416eb439c8264248'
    rows = read(manifest)['files']
    for row in rows:
        assert sha(parent/row['path']) == row['sha256'], 'G1 changed: '+row['path']
        assert sha(target/row['path']) == row['sha256'], 'Copied G1 changed: '+row['path']
    reports = [read(path) for path in (a.clock_report, a.lifecycle_report)]
    for report in reports:
        assert report.get('passed', report.get('status') == 'passed'), 'Local gate failed'
    protected = []
    assert sha(a.workspace/'participant.zip') == '93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    with zipfile.ZipFile(a.workspace/'participant.zip') as z:
        for task in ('pingpang', 'basketball'):
            identity = read(target/task/'.integrity.json')
            assert (target/task/'.integrity.json').read_bytes() == z.read('participant/'+task+'/.integrity.json')
            for name, digest in identity['protected'].items():
                actual = target/task/name
                assert sha(actual) == digest
                assert actual.read_bytes() == z.read('participant/'+task+'/'+name)
                protected.append(task+'/'+name)
    files = []
    for path in sorted(target.rglob('*')):
        if not path.is_file():
            continue
        assert '__pycache__' not in path.parts
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        files.append(dict(path=path.relative_to(target).as_posix(), bytes=path.stat().st_size, sha256=sha(path)))
    added = [r['path'] for r in files if r['path'] not in {r['path'] for r in rows}]
    assert len(files) == 167 and len(added) == 5
    generator = {}
    exec(compile((exp/'code/prepare_g2.py').read_text(encoding='utf8'), 'prepare_g2.py', 'exec'), generator)
    actual = target/'pingpang/participant/generalization_time_v001/solution.py'
    assert actual.read_bytes() == generator['SOLUTION'].encode('utf8')
    output_manifest = exp/'runtime_manifest_g2.json'
    save_new(output_manifest, dict(files=files))
    save_new(exp/'analysis/g2_implementation_seal.json', dict(
        schema='g2_native_2d_time_implementation_seal.v1',
        entry='participant.generalization_time_v001.solution:Solution',
        complete_runtime_files=len(files), copied_parent_files_unchanged=len(rows),
        added_files=added, official_protected_files_exact=len(protected),
        official_integrity_manifests_exact=2,
        unchanged_defaults=['pingpang/participant/solution.py','basketball/participant/solution.py'],
        runtime_manifest_sha256=sha(output_manifest),
        protocol_sha256=sha(exp/'analysis/g2_protocol_v001.json'),
        clock_report_sha256=sha(a.clock_report), lifecycle_report_sha256=sha(a.lifecycle_report),
        source_audit_sha256=sha(exp/'runs/20261028_g2_source_audit_v001/source_audit.json'),
        native_time_reuse=read(exp/'versions/v002/parent_manifest.json')['reused_native_time'],
        audit_scope='second route final static candidate -> G1 geometry -> native 2D time only',
        head_sources_features_normalization_weights_thresholds_unchanged=True,
        head_input_values_may_change=True, full_chain_clock_unified=False,
        real_video_accuracy_evaluated=False, full_inference_fps_measured=False,
        gpu_decoder_mapping_verified=False, public15_used=False, protected66_used=False,
        training=0, ssh=0, adopted_over_static=False))
    print(json.dumps(dict(runtime_files=len(files), unchanged_parent_files=len(rows),
        official_protected_files=len(protected), added_files=len(added),
        runtime_manifest_sha256=sha(output_manifest))))


if __name__ == '__main__':
    main()
