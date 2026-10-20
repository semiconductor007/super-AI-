"""Portable audit evidence bundle, with no project execution or data mutation."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path('D:/mCloudDownload')
EXP = ROOT / 'experiments/20261020_ds_generalization_intake'


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    dest = EXP / 'delivery'
    dest.mkdir(exist_ok=True)
    archive = dest / 'DS两项工作_队友审计交接_20261020.zip'
    if archive.exists():
        raise FileExistsError('Preserve the old bundle; choose a new version name')
    files = {}

    def add(p):
        p = p.resolve()
        relative = p.relative_to(ROOT.resolve()).as_posix()
        if not p.is_file():
            raise FileNotFoundError(p)
        files[relative] = p

    def tree(p, exclude=()):
        for f in p.rglob('*'):
            if f.is_file() and not any(part in exclude for part in f.relative_to(p).parts):
                add(f)

    # Core reproducibility inputs from the previous audit (includes the 230
    # features, exact public diagnostics, old head, masks and annotations).
    prior = read(ROOT / 'experiments/20261020_pipeline_combination_audit/analysis/source_manifest.json')
    previous_changes = []
    for item in prior['inputs'] + prior['local_raw_outputs']:
        p = ROOT / item['path']
        add(p)
        actual = digest(p.read_bytes())
        if actual != item['sha256']:
            previous_changes.append(dict(path=p.relative_to(ROOT).as_posix(),
                                         expected_old_sha256=item['sha256'], actual_sha256=actual))
    tree(ROOT / 'deepseek_audit/experiments', ('__pycache__',))
    tree(ROOT / 'deepseek_audit/20261020_pingpang_idea_review', ('data', 'runs', '__pycache__'))
    tree(ROOT / 'experiments/20261020_pipeline_combination_audit', ('__pycache__',))
    tree(EXP, ('delivery', '__pycache__'))
    for rel in ('AGENTS.md', 'STATUS.md', 'README.md',
                'experiments/20261016_event_verifier/实验记录.md',
                'experiments/20261018_event_selector_integration/实验记录.md',
                'experiments/20261018_p3_compact_diagnostics/实验记录.md'):
        add(ROOT / rel)
    frozen_manifest = ROOT / 'experiments/20261018_p3_compact_diagnostics/analysis/runtime_manifest.json'
    add(frozen_manifest)
    runtime_base = ROOT / 'experiments/20261018_p3_compact_diagnostics/versions/v001'
    missing_runtime = []
    for rel, sha in read(frozen_manifest)['files'].items():
        p = runtime_base / rel
        if p.suffix in ('.py', '.json', '.md', '.sh', '.txt'):
            add(p)
        elif p.relative_to(ROOT).as_posix() not in files:
            missing_runtime.append(dict(path=p.relative_to(ROOT).as_posix(),
                                        sha256=sha, bytes=p.stat().st_size if p.is_file() else None,
                                        purpose='Required only when running the corresponding full model/video path'))
    task = (EXP / '队友审计任务书.md').read_bytes()
    packed = {'先读_队友审计任务书.md': task}
    for rel, p in sorted(files.items()):
        packed['project/' + rel] = p.read_bytes()
    metadata = dict(created_at=datetime.now().astimezone().isoformat(),
                    use='Astra audit of DS cross-source evaluation and 3D failure/fallback; not a deployable submission',
                    candidate_commit='6ba55c3a1997fafda9c556b2648799a68d539e99',
                    included_features=230, omitted_runtime_assets=missing_runtime,
                    omitted_groups=['raw videos and DS video copies', 'server environments and engine caches'],
                    changed_since_previous_audit_manifest=previous_changes,
                    no_model_execution=True,
                    files=[dict(path=name, bytes=len(data), sha256=digest(data)) for name, data in packed.items()])
    manifest = json.dumps(metadata, ensure_ascii=False, indent=2).encode('utf8') + b'\n'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in packed.items():
            z.writestr(name, data)
        z.writestr('文件清单与外部资产.json', manifest)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == len(packed) + 1
        for row in metadata['files']:
            assert digest(z.read(row['path'])) == row['sha256'], row['path']
    receipt = dict(status='verified', archive=archive.relative_to(ROOT).as_posix(),
                   bytes=archive.stat().st_size, sha256=digest(archive.read_bytes()),
                   members=len(packed)+1, uncompressed_bytes=sum(map(len, packed.values()))+len(manifest),
                   omitted_runtime_assets=missing_runtime,
                   changed_since_previous_audit_manifest=previous_changes,
                   verified='all member SHA256, unique paths and ZIP CRC',
                   training_runs=0, model_forwards=0, ssh_calls=0)
    (dest / '交接包回执.json').write_bytes(json.dumps(receipt,ensure_ascii=False,indent=2).encode('utf8')+b'\n')
    print(json.dumps(receipt, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
