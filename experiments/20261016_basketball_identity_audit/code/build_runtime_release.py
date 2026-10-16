"""Build an additive, hash-verifiable runtime bundle; no GT, videos or experiments."""
import argparse, hashlib, io, json, pathlib, subprocess, tarfile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main(a):
    participant = a.repo / 'participant/basketball/participant'
    contents = {}
    for package in ['bb_bytetrack_v1', 'bb_tracker_ablation_v1', 'bb_low_recovery_v1',
                    'bb_detector_finetuned_v1', 'bb_tracklet_link_v1']:
        for p in (participant / package).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                contents['participant/basketball/participant/' + p.relative_to(participant).as_posix()] = p.read_bytes()
    for name in ['bb_reid_v1/__init__.py', 'bb_reid_v1/embedder.py', 'bb_reid_v1/LICENSE_OSNET',
                 'bb_reid_v1/PROVENANCE.md', 'bb_reid_finetuned_v1/model_card.json',
                 'configs/bb_low_recovery_v1.json', 'configs/bb_tracklet_link_v1.json',
                 'weights/player_basketball_D1.onnx', 'weights/osnet_x0_25_basketball_v1.onnx']:
        contents['participant/basketball/participant/' + name] = (participant / name).read_bytes()
    contents['licenses/LICENSE_ULTRALYTICS_AGPL3'] = a.ultralytics_license.read_bytes()
    for package in ['bb_detector_finetuned_v1', 'bb_reid_finetuned_v1']:
        card = json.loads((participant / package / 'model_card.json').read_text(encoding='utf-8'))
        assert digest((participant / card['weight']).read_bytes()) == card['weight_sha256']
    verification = json.loads(a.evidence.read_text(encoding='utf-8'))
    assert verification['all_checks_passed'], 'Do not label an unsuccessful candidate as the release'
    original = json.loads(a.original_hashes.read_text(encoding='utf-8'))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a.repo, text=True).strip()
    manifest = {'name': 'basketball_D1_L2_runtime_v1', 'code_commit': commit,
        'entrypoint': 'participant.bb_tracklet_link_v1.solution:Solution',
        'additive_only': True, 'official_framework_and_default_entry_unchanged': True,
        'required_original_source_receipt': original,
        'contains_GT_videos_engines_or_experiments': False,
        'licenses': 'D1 Ultralytics AGPL-3.0; ByteTrack and OSNet MIT; original provenance retained',
        'output_latency': 'All tracks are emitted at finish_video, not live frame by frame',
        'acceptance_evidence_sha256': digest(a.evidence.read_bytes()),
        'files': [{'path': name, 'bytes': len(raw), 'sha256': digest(raw)} for name, raw in sorted(contents.items())]}
    documentation = '''# 篮球 D1_L2 运行包

将包内 participant/ 合并到原官方工程所在目录。只添加候选，保持原 solution.py 和官方框架不变；同名文件存在时先比较清单 SHA，内容不一致不要覆盖。

在官方固定环境、basketball 任务目录显式运行：

```bash
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage/participant/basketball
python integrity.py --verify
python scripts/check_env.py
python run.py --input <输入目录> --output <新的输出目录> --solution participant.bb_tracklet_link_v1.solution:Solution --decoder gpu
```

输入目录和运行方式遵循官方 manifest。首次 TensorRT 引擎构建约需数分钟，缓存命中后直接加载；测速需区分准备/构建和正式推理。此包不含机器相关引擎、原始数据或 GT，不需 experiments/ 参与推理。原默认入口未切换；篮球入口不应直接通过全局 SOLUTION 用于乒乓球联合运行。

该方案在视频结束时统一输出轨迹，符合当前官方生命周期，但不提供逐帧低延迟直播输出。权重只适用于当前篮球球员检测与单视频身份跟踪；跨视频 track_id 没有同人保证。运行所需固定包沿用官方环境，不升级 torch/numpy/ORT/TensorRT。

manifest.json 包含每份文件 SHA256、源代码提交、原框架前置证据。内部留出成绩见 acceptance.json；它是标准 TrackEval 结果，不是平台隐藏分。D1 权重来源遵循 Ultralytics AGPL-3.0，ByteTrack/OSNet 的 MIT 原文随包保留；不能将整个组合改称 MIT。最终提交仍需队长明确选择篮球入口，并依平台规则完成联合打包和提交。
'''
    a.output.parent.mkdir(parents=True, exist_ok=True)
    assert not a.output.exists()
    generated = {'manifest.json': json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'),
                 'README_运行说明.md': documentation.encode('utf-8'),
                 'acceptance.json': a.evidence.read_bytes()}
    with tarfile.open(a.output, 'w:gz') as archive:
        for name, raw in sorted({**contents, **generated}.items()):
            member = tarfile.TarInfo(name); member.size = len(raw); member.mode = 0o644
            archive.addfile(member, io.BytesIO(raw))
    with tarfile.open(a.output, 'r:gz') as archive:
        assert {m.name for m in archive.getmembers()} == set(contents) | set(generated)
        for name, raw in contents.items():
            assert archive.extractfile(name).read() == raw
    receipt = {**manifest, 'archive': str(a.output), 'archive_sha256': digest(a.output.read_bytes()),
               'archive_bytes': a.output.stat().st_size, 'all_members_reopened_and_verified': True}
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(contents), 'bytes': receipt['archive_bytes'], 'sha256': receipt['archive_sha256']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['repo', 'output', 'receipt', 'evidence', 'original-hashes', 'ultralytics-license']:
        p.add_argument('--' + name, type=pathlib.Path, required=True)
    main(p.parse_args())
