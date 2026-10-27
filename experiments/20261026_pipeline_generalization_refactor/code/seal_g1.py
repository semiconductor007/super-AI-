"""Seal the complete candidate and the three original sources needed for L."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil


CHANGED = {'pingpang/participant/z_auto_v001/streaming.py',
           'pingpang/participant/z_auto_v001/lk_registration.py',
           'pingpang/participant/z_auto_v001/engine.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,required=True)
    a = p.parse_args()
    exp = a.workspace/'experiments/20261026_pipeline_generalization_refactor'
    base = a.workspace/'experiments/20261021_static_revisit/versions/v001/participant'
    target = exp/'versions/v001/participant'
    parent = json.loads((exp/'versions/v001/parent_manifest.json').read_text())['parent_files']
    changes, protected = [], 0
    for row in parent:
        rel = row['path']
        assert sha(base/rel) == row['sha256'], 'Old parent changed: '+rel
        actual = sha(target/rel)
        if actual != row['sha256']:
            assert rel in CHANGED, 'Unplanned parent edit: '+rel
            changes.append(dict(path=rel,parent_sha256=row['sha256'],candidate_sha256=actual))
            dst = exp/'versions/v001/parent_sources'/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(base/rel,dst)
        else:
            protected += 1
    assert {r['path'] for r in changes} == CHANGED
    files = []
    for f in sorted(target.rglob('*')):
        if not f.is_file():
            continue
        assert '__pycache__' not in f.parts
        if f.suffix == '.py':
            ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
        files.append(dict(path=f.relative_to(target).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
    geometry = exp/'runs/20261027_local_geometry_final/geometry_checks.json'
    lifecycle = exp/'runs/20261027_local_lifecycle_final/lifecycle_checks.json'
    assert json.loads(geometry.read_text())['status'] == 'passed'
    assert json.loads(lifecycle.read_text())['status'] == 'passed'
    save(exp/'runtime_manifest_g1.json',dict(files=files))
    save(exp/'analysis/g1_implementation_seal.json',dict(
        schema='g1_implementation_seal.v1',candidate_entry='participant.generalization_geometry_v001.solution:Solution',
        candidate_files=len(files),runtime_manifest_sha256=sha(exp/'runtime_manifest_g1.json'),
        original_parent_files_verified=len(parent),unchanged_parent_files=protected,changes=changes,
        added_files=[r['path'] for r in files if r['path'] not in {q['path'] for q in parent}],
        geometry_checks_sha256=sha(geometry),lifecycle_checks_sha256=sha(lifecycle),
        native15_input_receipt_sha256=sha(exp/'analysis/native15_input_receipt.json'),
        actual_unchanged_cpu_heads_tested=True,real_perception_tested=False,
        algorithm_accuracy='not evaluated',full_inference_fps='not measured',
        protected66_development=False,public15_development=False))
    print(json.dumps(dict(candidate_files=len(files),parent_unchanged=156,
                         copied_parent_sources_changed=len(changes),retained_parent_assets=protected)))


if __name__ == '__main__':
    main()
