"""Keep compact, hash-checked evidence; bulk arrays and predictions stay local."""
import argparse
import pathlib
import shutil

from common import read, save, sha

RUNS = ('cal_sparse', 'cal_timeline', 'cal_compare', 'cal_compare_v2', 'dev_frozen',
        'cal_clusters', 'dev_sparse', 'dev_clusters', 'official_CPU_two', 'audit_boxes',
        'delivery', 'official_C01_isolated', 'delivery_v2', 'official_C01_isolated_v2')
CONSOLES = ('cal_sparse', 'cal_timeline', 'cal_compare', 'cal_compare_v2', 'dev_frozen',
            'cal_clusters', 'dev_sparse', 'dev_clusters', 'official_CPU_two', 'audit_boxes',
            'package', 'official_C01_isolated', 'package_v2', 'official_C01_isolated_v2')


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    assert read(a.root/'official_C01_isolated_v2/process.json')['exit_code'] == 0
    records, bulk = [], []
    for run in RUNS:
        for p in sorted((a.root/run).rglob('*')):
            if not p.is_file() or any(part == 'isolated' for part in p.relative_to(a.root).parts):
                continue
            if p.name in {'tracklets.json', 'samples.json'} or p.suffix in ['.npy','.npz','.jsonl','.gz']:
                bulk.append({'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)})
                continue
            if p.suffix not in ['.json','.txt','.log']:
                continue
            relative = p.relative_to(a.root)
            if p.suffix == '.log':
                relative = relative.with_name(p.stem+'_console.txt')
            target = a.output/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if p.suffix in ['.txt','.log']:
                value = p.read_text(encoding='utf-8', errors='replace')
                target.write_text(value.rstrip() + '\n' if value else '', encoding='utf-8', newline='\n')
            else:
                shutil.copyfile(p,target)
            records.append({'path': str(p), 'raw_SHA256': sha(p),
                            'archive_path': relative.as_posix(), 'archive_SHA256': sha(target)})
    for run in CONSOLES:
        for kind in ['stdout','stderr']:
            p = a.root/f'{run}_{kind}.txt'
            target = a.output/'console'/p.name
            target.parent.mkdir(exist_ok=True)
            value = p.read_text(encoding='utf-8', errors='replace')
            target.write_text(value.rstrip() + '\n' if value else '', encoding='utf-8', newline='\n')
            records.append({'path': str(p), 'raw_SHA256': sha(p),
                            'archive_path': target.relative_to(a.output).as_posix(), 'archive_SHA256': sha(target)})
    for name in ['cluster_cal_source.py','verify_official_gap3_source.py']:
        p = a.root/name
        target = a.output/name
        shutil.copyfile(p,target)
        records.append({'path': str(p), 'raw_SHA256': sha(p),
                        'archive_path': name, 'archive_SHA256': sha(target)})
    save(a.output/'archive_manifest.json', records)
    save(a.output/'bulk_locations.json', bulk)
    print({'small_records': len(records), 'large_assets_by_hash_only': len(bulk)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['root','output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    main(p.parse_args())
