"""Restore the frozen E07 runtime for a bounded local contract review."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
GIT = Path('C:/Users/user/AppData/Local/Temp/comb-audit-20261020')
REV = '1d255097030d9f371959f2a6a2d5aeba59088dbd'
PREFIX = 'experiments/20261022_e07_async_reference/'

def blob(rel):
    return subprocess.check_output(['git', '-C', str(GIT), 'show', REV + ':' + PREFIX + rel])

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    global GIT
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=GIT)
    ap.add_argument('--asset-runtime', type=Path,
                    default=WORKSPACE / 'experiments/20261021_static_revisit/versions/v001/participant')
    ap.add_argument('--official-package', type=Path, default=WORKSPACE / 'participant.zip')
    args = ap.parse_args()
    GIT = args.repo.resolve()
    runtime = ROOT / 'versions/v001/participant'
    if runtime.exists():
        raise FileExistsError(runtime)
    manifest_raw = blob('runtime_manifest.json')
    manifest = json.loads(manifest_raw)
    external_source = args.asset_runtime.resolve()
    tracked = set(subprocess.check_output(['git', '-C', str(GIT), 'ls-tree', '-r', '--name-only', REV,
                  PREFIX + 'versions/v001/participant/']).decode().splitlines())
    sources = []
    for row in manifest['files']:
        rel = 'versions/v001/participant/' + row['path']
        if PREFIX + rel in tracked:
            data = blob(rel)
            source = 'frozen_git_blob'
        else:
            data = (external_source / row['path']).read_bytes()
            source = 'existing_external_asset_verified_by_sha'
        assert digest(data) == row['sha256'] and len(data) == row['bytes'], row['path']
        dest = runtime / row['path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        sources.append(dict(path=row['path'], sha256=row['sha256'], source=source))
    for rel in ['runtime_manifest.json', 'README.md', '实验记录.md',
                'analysis/full_result.json', 'analysis/gpu_reference_probe.json',
                'analysis/lifecycle_checks.json', 'code/check_lifecycle.py']:
        dest = ROOT / 'source_evidence' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob(rel))
    # Existing CPU check uses this relative layout and produces a new report.
    (ROOT / 'code/check_lifecycle_original.py').write_bytes(blob('code/check_lifecycle.py'))
    (ROOT / 'runtime_manifest.json').write_bytes(manifest_raw)
    official = args.official_package.resolve()
    import zipfile
    with zipfile.ZipFile(official) as z:
        framework = []
        for task in ['pingpang', 'basketball']:
            integrity = json.loads((runtime / task / '.integrity.json').read_text())['protected']
            for rel, expected in integrity.items():
                local = (runtime / task / rel).read_bytes()
                orig = z.read('participant/' + task + '/' + rel)
                assert digest(local) == expected == digest(orig), (task, rel)
                framework.append(task + '/' + rel)
        for rel in ['run_all.sh', 'README.md']:
            assert (runtime / rel).read_bytes() == z.read('participant/' + rel)
    receipt = dict(source_commit=REV, runtime_files=len(sources),
                   git_files=sum(x['source'] == 'frozen_git_blob' for x in sources),
                   external_assets=sum(x['source'] != 'frozen_git_blob' for x in sources),
                   protected_files_equal_original=len(framework),
                   root_entry_equal_original=True, files=sources)
    (ROOT / 'analysis').mkdir(exist_ok=True)
    (ROOT / 'analysis/snapshot_verification.json').write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'files'}))

if __name__ == '__main__':
    main()
