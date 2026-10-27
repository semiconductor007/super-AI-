"""Copy only the sealed 156 runtime assets; never copy datasets or outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    a = p.parse_args()
    exp = a.workspace / 'experiments/20261026_pipeline_generalization_refactor'
    source = a.workspace / 'experiments/20261021_static_revisit/versions/v001/participant'
    manifest = a.workspace / 'experiments/20261021_static_revisit/runtime_manifest.json'
    assert sha(manifest) == '4941924442c8156c07504a053e8c5ebc3e00b17eec375720ba936689f3f5ec68'
    rows = json.loads(manifest.read_text(encoding='utf8'))['files']
    assert len(rows) == 156
    target = exp / 'versions/v001/participant'
    if target.exists():
        raise SystemExit('Candidate already exists; refusing to overwrite.')
    # Validate all source files before creating the candidate.
    for r in rows:
        assert sha(source / r['path']) == r['sha256'], r['path']
    for r in rows:
        dst = target / r['path']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / r['path'], dst)
        assert sha(dst) == r['sha256'], r['path']
    out = dict(parent_manifest_sha256=sha(manifest), parent_files=rows,
               copied_assets=len(rows), entry='participant.generalization_geometry_v001.solution:Solution',
               source='experiments/20261021_static_revisit/versions/v001/participant')
    (exp / 'versions/v001/parent_manifest.json').write_bytes(
        (json.dumps(out, ensure_ascii=False, indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(copied=len(rows), destination=str(target), all_hashes_match=True)))


if __name__ == '__main__':
    main()
