"""Add the frozen refinements to the verified October runtime, then stage it in isolation."""
import argparse
import hashlib
import io
import json
import pathlib
import subprocess
import tarfile

from common import read, recorded_run, save, sha

ENTRY = 'participant.bb_cluster_link_v1.solution:Solution'
PREFIX = 'participant/basketball/participant/'
BASE_SHA = '3d6c1376e8db437c939db6498deee22023f31b50c0dd559c3bcb84a64808644d'
ADDITIONS = ('bb_tracklet_refine_v1/__init__.py', 'bb_tracklet_refine_v1/refinement.py',
             'bb_tracklet_refine_v1/solution.py', 'bb_cluster_link_v1/__init__.py',
             'bb_cluster_link_v1/linker.py', 'bb_cluster_link_v1/solution.py',
             'configs/bb_tracklet_refine_v1.json', 'configs/bb_cluster_link_v1.json')


def digest(b):
    return hashlib.sha256(b).hexdigest()


def main(a):
    assert sha(a.base) == BASE_SHA
    assert read(a.dev/'process.json')['exit_code'] == 0
    contents = {}
    with tarfile.open(a.base, 'r:gz') as source:
        base = json.load(source.extractfile('manifest.json'))
        for row in base['files']:
            name = row['path']
            raw = source.extractfile(name).read()
            assert digest(raw) == row['sha256'] and len(raw) == row['bytes']
            assert not name.startswith(PREFIX) or (a.repo/name).read_bytes() == raw
            contents[name] = raw
    for name in ADDITIONS:
        full = PREFIX + name
        assert full not in contents
        contents[full] = (a.repo/full).read_bytes()
    for name, raw in contents.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    expected_framework = dict(base['required_original_source_receipt']['expected_framework_hashes'])
    for name, expected in read(a.repo/'participant/basketball/.integrity.json')['protected'].items():
        full = 'participant/basketball/' + name
        assert full not in expected_framework or expected_framework[full] == expected
        expected_framework[full] = expected
    manifest = {
        'entrypoint': ENTRY, 'old_bundle_SHA256': BASE_SHA, 'no_new_weights': True,
        'source_base_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=a.repo, text=True).strip(),
        'source_versions_are_pinned_by_file_sha256': True,
        'expected_framework_hashes': expected_framework,
        'files': [{'path': n, 'bytes': len(b), 'sha256': digest(b)} for n,b in sorted(contents.items())],
        'default_entry_changed': False, 'target_gpu_speed_verified': False,
    }
    guide = """# 篮球候选：短缺帧补框与轨迹组再关联

在原官方工程目录合并包内 participant/，按 manifest.json 核验文件，同名异哈希文件不要覆盖。
复用 D1 和 R2 两份模型及原固定环境；保持原默认入口及框架文件。

从篮球任务目录运行：

```bash
python integrity.py --verify
python scripts/check_env.py
python run.py --input <篮球输入目录> --output <新输出目录> --solution participant.bb_cluster_link_v1.solution:Solution --decoder gpu
```

新候选在每段视频结束时输出。它不需要实验目录、训练数据或另一个模型。
本包记录开发集诊断，未测新候选的目标卡完整 FPS 或官方隐藏分。
联合提交前需另行整合并同批测速，勿给两题套用同一个篮球入口。
许可及权重来源随原包保留。
"""
    generated = {'manifest.json': json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'),
                 'README_运行说明.md': guide.encode('utf-8'),
                 'dev_diagnostics.json': (a.dev/'results.json').read_bytes()}
    bundle = a.output/'basketball_D1_L2_GAP3_C01_candidate.tar.gz'
    with tarfile.open(bundle, 'w:gz') as target:
        for name, raw in sorted({**contents, **generated}.items()):
            member = tarfile.TarInfo(name)
            member.mode, member.size = 0o644, len(raw)
            target.addfile(member, io.BytesIO(raw))
    stage = a.output/'isolated'
    stage.mkdir()
    with tarfile.open(bundle, 'r:gz') as target:
        members = target.getmembers()
        assert len(members) == len(contents) + len(generated)
        assert {member.name for member in members} == set(contents) | set(generated)
        for member in members:
            path = (stage/member.name).resolve()
            assert member.isfile() and path.is_relative_to(stage.resolve()) and not path.exists()
            raw = target.extractfile(member).read()
            assert raw == ({**contents, **generated})[member.name]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    for name, expected in manifest['expected_framework_hashes'].items():
        if name.startswith('participant/basketball/'):
            raw = (a.repo/name).read_bytes()
            assert digest(raw) == expected and not (stage/name).exists(), name
            path = stage/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    save(a.output/'verification.json', {'entry': ENTRY, 'archive': str(bundle), 'archive_sha256': sha(bundle),
         'archive_bytes': bundle.stat().st_size, 'runtime_and_license_files': len(contents),
         'all_archive_members_verified': True, 'stage': str(stage), 'manifest': manifest})
    print(bundle, sha(bundle), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['repo','base','dev','output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))
