"""Build an isolated team handoff without protected evaluation material."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import zipfile

def sha(data):
    return hashlib.sha256(data).hexdigest()

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(name)
    return p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    root = args.root.resolve()
    exp = Path(__file__).resolve().parent
    name = '20261022_相邻事件选择_队友完整交接_v001'
    out = root / name
    archive = root / (name + '.zip')
    if out.exists() or archive.exists():
        raise FileExistsError('Output already exists; use a new delivery version.')
    out.mkdir()
    sources = []
    def copy(src, dest):
        data = src.read_bytes()
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return sha(data)
    for n in ['先读_任务与完成标准.md', '给队友agent的开场说明.txt', 'verify_bundle.py']:
        copy(exp / n, n)
    copy(root / 'AGENTS.md', 'AGENTS.md')
    frozen = json.loads((root / 'experiments/20261021_evaluation_freeze/protected_videos.json').read_text(encoding='utf-8-sig'))
    protected = set(frozen['protected_video_ids'])
    dump(out / 'data/protected66_ids_only.json', {'protected_video_ids': sorted(protected), 'rule': 'ID denylist only. No development or automatic evaluation.'})

    latest = root / 'experiments/20261021_static_revisit'
    manifest = json.loads((latest / 'runtime_manifest.json').read_text(encoding='utf-8-sig'))
    for item in manifest['files']:
        data = (latest / 'versions/v001/participant' / item['path']).read_bytes()
        assert sha(data) == item['sha256'] and len(data) == item['bytes'], item['path']
        target = out / 'baseline/participant' / item['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    assert len(manifest['files']) == 156
    dump(out / 'baseline/runtime_manifest.json', manifest)
    dump(out / 'baseline/identity.json', {
        'source_commit': '39a6ee006af0e54ad2c03f48fffdfe8602f18f03',
        'entrypoint': 'participant.static_revisit_v001.solution:Solution',
        'source_path': 'experiments/20261021_static_revisit/versions/v001/participant',
        'default_entry_is_not_this_candidate': True,
        'runtime_file_count': 156,
        'status': 'Current research candidate; cross-environment drift remains unresolved.'})

    delivery = root / '20261022_88段分层诊断与消融_v001/实验源码与原始记录.zip'
    sources.append({'path': str(delivery.relative_to(root)), 'sha256': sha(delivery.read_bytes()), 'use': 'Complete original 88-only stage evidence extracted unchanged.'})
    with zipfile.ZipFile(delivery) as z:
        prefix = 'train88_stage_diagnosis_20261022/'
        inputs = json.loads(z.read(prefix + 'execution/prepared/inputs.json'))
        labels = json.loads(z.read(prefix + 'execution/scoring_inputs/train88_labels.json'))
        policy = json.loads(z.read(prefix + 'execution/prepared/policy.json'))
        allowed = set(policy['allowed_train_video_ids'])
        assert len(allowed) == 88 and not allowed & protected
        assert {v['video_id'] for v in inputs['videos']} == allowed
        assert {s['video_id'] for s in labels['segments']} == allowed
        for info in z.infolist():
            if info.is_dir():
                continue
            p = safe_name(info.filename)
            target = out / 'evidence' / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
    dump(out / 'data/allowed_train88_ids.json', {'allowed_train_video_ids': sorted(allowed)})

    old = root / '20261021_两任务本地实验与复核_v001/实验源码与原始记录.zip'
    extracted = []
    with zipfile.ZipFile(old) as z:
        prefix = 'two_tasks_intake_20261021/'
        for info in z.infolist():
            rel = info.filename.removeprefix(prefix)
            if not info.is_dir() and (rel.startswith(('event_identity/', 'geometry_audit/')) or rel == 'task_b/实验记录.md'):
                target = out / 'evidence/two_tasks_selected' / safe_name(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
                extracted.append(info.filename)
    sources.append({'path': str(old.relative_to(root)), 'sha256': sha(old.read_bytes()), 'included_members': extracted, 'use': 'Curated geometry/identity audit and rejected B experiment report; not a complete copy.'})

    train = root / '官方乒乓球数据_20261011/01_官方原版训练集_154段.zip'
    video_records = []
    with zipfile.ZipFile(train) as src, zipfile.ZipFile(out / 'data/train88_videos.zip', 'w', compression=zipfile.ZIP_STORED) as dst:
        for v in inputs['videos']:
            data = src.read(v['video_path'])
            assert sha(data) == v['video_sha256'], v['video_id']
            dst.writestr(v['video_path'], data)
            video_records.append({'video_id': v['video_id'], 'archive_member': v['video_path'], 'bytes': len(data), 'sha256': sha(data)})
    dump(out / 'data/train88_manifest.json', {'scope': '88 allowed videos only, original bytes, no original annotations or protected videos', 'videos': video_records})
    copy(root / '官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip', 'data/public15_official.zip')
    for src, dest in [
        (latest / 'README.md', 'evidence/latest_public/README.md'),
        (latest / 'received/server_evidence.tar.gz', 'evidence/latest_public/server_evidence.tar.gz'),
        (latest / 'code/frozen_scorer.py', 'evidence/latest_public/frozen_scorer.py'),
        (latest / 'public_input_manifest.json', 'evidence/latest_public/public_input_manifest.json')]:
        copy(src, dest)

    index = '''# 证据索引与用法

## 从哪里开始

1. `baseline/participant/`：当前完整候选，权重与离线依赖齐备。以SHA清单为身份依据。
2. `evidence/train88_stage_diagnosis_20261022/实验记录.md`：队友V002在88段上的真实运行及消融总报告。
3. 同目录 `analysis_results/missed_coverage_diagnosis_v001.md`：104个漏覆盖区间的分层归因，47个E03冲突线索。
4. 同目录 `review/z融合丢失11例复核.md`、`review/2D优先对照独立审查.md`：融合损失及已失败对照。
5. 同目录 `analysis_results/阶段与三项固定消融报告.md`、`review/上游五项独立审查.md`：各层收益与删层取舍。
6. `evidence/two_tasks_selected/geometry_audit/`、`event_identity/`和`task_b/实验记录.md`：DS几何/近邻假设纠正和失败结果。这部分是精选，报告里的其他相对链接不保证包含；完整原交付的SHA在SOURCE_PROVENANCE.json，后续冲突实验所需88证据已完整包含在第二项。
7. `evidence/latest_public/server_evidence.tar.gz`：最新static与父版的公开15段完整对照原始证据；可在独立目录解压。不是88段数据。

## 88段数据及复算入口

- `data/train88_videos.zip`：只含88个允许视频。解压后保留 `pp_train_data/rallies_videos/...` 结构。
- `evidence/train88_stage_diagnosis_20261022/execution/prepared/inputs.json`：原PTS、标准帧映射、137片段；推理输入不包含答案。
- 同目录 `execution/scoring_inputs/train88_labels.json`：评分标签，和推理输入分开。
- 同目录 `server_results/runs/train88_v001/`：真实V002输出、诊断、stage_streams、日志和状态。
- 同目录 `analysis_code/`：阶段重放、去层、漏覆盖诊断；`delivery_tools/reproduce_public.py`及review中的portable复算材料：公开复核入口。先看参数帮助，适配路径，不把历史V002入口当最新入口。
- 旧runner可能寻找 `datasets/pp_train_data.zip`。本包train88 ZIP可作为显式数据源/配置路径，不能伪称其ZIP整体SHA与154完整包相同；逐视频SHA和输入映射已核验相同。
- 旧V002 restored副本不重复存大权重。需要复现旧V002时按其manifest从baseline/participant匹配SHA恢复到独立工作副本；禁止仅凭文件名覆盖。当前开发用的baseline完整156文件已经包含权重。

## 公开数据

`data/public15_official.zip`保留官方原目录、manifest和GT。先解压读取说明，再设置官方输入位置。它是已用开发/回归集。

## 兼容与缺项

包内旧代码保留了原机绝对路径和历史记录，不承诺解压后所有旧命令零改动可跑；请在新实验配置里调整路径。算法及数据字节无需变化。服务器官方Python/固定GPU环境仍须事前检查。SSH认证由接收者通过已有授权安排，包内不含凭据。

66段只有拒绝ID元数据；不得从其他目录补入其标签、素材、预测或评估结果。全局STATUS没有打包，避免夹带冻结评估记录。
'''
    (out / '证据索引.md').write_text(index, encoding='utf-8')
    (exp / '证据索引.md').write_text(index, encoding='utf-8')
    dump(out / 'SOURCE_PROVENANCE.json', sources)
    dump(exp / 'SOURCE_PROVENANCE.json', sources)
    records = []
    for f in sorted(out.rglob('*')):
        if f.is_file():
            records.append({'path': f.relative_to(out).as_posix(), 'bytes': f.stat().st_size, 'sha256': sha(f.read_bytes())})
    dump(out / 'BUNDLE_MANIFEST.json', {'files': records, 'runtime_file_count': 156, 'allowed_video_count': 88, 'protected_video_count': 66})
    print(json.dumps({'phase': 'payload_ready', 'files': len(records), 'bytes': sum(i['bytes'] for i in records)}, ensure_ascii=False), flush=True)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                compression = zipfile.ZIP_STORED if f.suffix.lower() in {'.zip', '.gz', '.mp4'} else zipfile.ZIP_DEFLATED
                z.write(f, name + '/' + f.relative_to(out).as_posix(), compress_type=compression)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in records:
            assert sha(z.read(name + '/' + item['path'])) == item['sha256'], item['path']
    receipt = {'archive': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha(archive.read_bytes()), 'payload_files': len(records), 'runtime_files_verified': 156, 'train_videos_verified': 88, 'protected_intersection': [], 'zip_crc_and_all_payload_sha': 'PASS', 'source_code_changed': False, 'new_gpu_runs': 0}
    dump(exp / 'DELIVERY_RECEIPT.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
