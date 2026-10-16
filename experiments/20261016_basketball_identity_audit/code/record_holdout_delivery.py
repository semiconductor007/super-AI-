"""Append completed evidence and write the reviewable basketball handoff."""
import datetime, hashlib, json, pathlib, shutil


REPO = pathlib.Path(__file__).resolve().parents[3]
EXP = REPO / 'experiments/20261016_basketball_identity_audit'
ROOT = REPO.parent / 'basketball_optimization_20261016'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def append(p, text):
    with p.open('ab') as stream:
        stream.write(('\n\n' + text.rstrip() + '\n').encode('utf-8'))


def main():
    evidence = EXP / 'analysis/gpu_holdout_v1'
    result = read(evidence / 'GPU_holdout_v1/comparison.json')
    verification = read(evidence / 'verification_recovered.json')
    recomputed = read(ROOT / 'holdout_recomputed_v2/verification.json')
    smoke = read(ROOT / 'releases/verification_v1/verification.json')
    assert verification['all_checks_passed']
    assert recomputed['all_3_variants_8_videos_all_metrics_exactly_match_original']
    assert smoke['no_experiment_imports'] and smoke['actual_model_frames'] == 40
    release = read(EXP / 'analysis/runtime_release_v1/manifest_receipt.json')
    assert hashlib.sha256(pathlib.Path(release['archive']).read_bytes()).hexdigest() == release['archive_sha256']
    for label in ['holdout_recomputed_v1', 'holdout_recomputed_v2']:
        target = evidence / label; target.mkdir(exist_ok=False)
        for source in (ROOT / label).glob('*.json'):
            shutil.copyfile(source, target / source.name)
    for name in ['process.json', 'verification.json', 'stdout_console.txt', 'stderr_console.txt']:
        source = ROOT / 'releases/verification_v1' / name
        target = EXP / 'analysis/runtime_release_v1' / name
        if source.suffix == '.txt':
            target.write_text('\n'.join(source.read_text(encoding='utf-8', errors='replace').splitlines()) + '\n',
                              encoding='utf-8', newline='\n')
        else:
            shutil.copyfile(source, target)
    table = '| 8段留出、4场、6000帧 | IDF1 | 标准MOTA | FN | FP | IDSW | GPU完整FPS（两次） |\n|---|---:|---:|---:|---:|---:|---|\n'
    for label in ['B0', 'D1_A', 'D1_L2']:
        row = result[label]; clear = row['CLEAR']; identity = row['Identity']
        speeds = ' / '.join(str(row['trials'][str(i)]['performance']['infer_fps']) for i in [1, 2])
        table += f"| {label} | {identity['IDF1']:.5%} | {clear['MOTA']:.5%} | {clear['CLR_FN']} | {clear['CLR_FP']} | {clear['IDSW']} | {speeds} |\n"
    games = '| 留出比赛 | B0 IDF1/MOTA | D1_L2 IDF1/MOTA |\n|---|---|---|\n'
    for game, row in result['D1_L2']['games'].items():
        old = result['B0']['games'][game]
        games += f"| {game} | {old['Identity']['IDF1']:.2%} / {old['CLEAR']['MOTA']:.2%} | {row['Identity']['IDF1']:.2%} / {row['CLEAR']['MOTA']:.2%} |\n"
    at = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    record = f'''## {at} 留出GPU完成、摘要恢复与运行包交付

采用候选D1_L2：20轮D1篮球检测器＋固定A低分续接＋最多每轨迹5张R2外观裁剪的片段身份衔接。本阶段新增训练0；D1/R2此前各一项固定20轮训练，检测器中断恢复不作新训练轮次。L2阈值在原6场训练侧cal固定，开发集只回归一次，随后冻结8段留出及门槛；未用留出扫参。推理只读视频、原跟踪结果及固定权重，不读GT或视频身份表。

服务器物理GPU1为RTX4090，原固定环境torch2.1.2/numpy1.26.4/ORT1.18.1/TRT8.6.1；独立工作树/mnt/storage/basketball_linyh_holdout_20261016。GPU_holdout_v1于17:00:16.200993开始，17:10:17.094809结束；父PID40754，B0/D1_A/D1_L2各两次，六个原官方run.py子进程全部退出0，各6000帧/8视频/每段750帧，共36000次真实模型帧推理。实际完整命令、子PID、退出码、准备/推理/总耗时、每帧完整性与输出格式在analysis/gpu_holdout_v1原始process/run_status/protocol/trials。TensorRT、GPU解码、L2的CUDA外观全部实际启用，解码无CPU回退、格式0错0警告、最大输出约0.015GB。D1_A/L2同一D1引擎，各方案重复预测逐字节相同；未修改原默认/框架。

{table}

{games}

预注册七项工作门槛全部通过：汇总IDF1/MOTA各≥60%、FN/FP/IDSW各低于B0、每场IDF1/MOTA不退步超过5pp、两次完整GPU速度均≥50FPS。四场L2两指标均高于B0；独行侠vs篮网IDF1仍59.05%，不宣称每场均达60%。D1_A速度55.5/62.3有运行波动，不能依据本批顺序对照声称L2比D1_A更快。L2采样GPU总占用峰值均1601MiB（含解码），主进程RSS采样峰值1508548KiB；一秒采样并非精确最高峰。L2准备2.0/2.1秒，正式推理94.0/96.5秒，run_status总计96.0/98.7秒。引擎为先前公开GPU阶段的相同SHA副本，本次build=0；首次另机无缓存仍需数分钟构建，不把它隐入冷启动速度。

六组预测先全部封存且固定源/输入哈希未变，再解析GT；predictions_sealed_before_GT.json保留此时间边界。6000帧留出现在已消耗，后续不能再称未见测试，也不能在同一留出上继续调参后声称独立收益。本地9段dev64.35%/85.81%为开发成绩；本轮61.40%/88.16%为首次独立留出，均是标准TrackEval IoU=.5的CLEAR/Identity。官方FP注释口径与此不同，未换算平台总分，未得到平台隐藏成绩。

**如实保留的两项辅助失败。** 服务器原批次在全部推理/评分完成、写最后verification.json时触发TypeError('Object of type bool_ is not JSON serializable')，父状态failed/exit1真实保留，不能称整批脚本退出0。没有丢失预测或comparison，也没有重跑/调参。archive_holdout_phase.py从已封存comparison JSON的原生Python值独立恢复verification_recovered.json，七项全通过；原服务器源和状态不改。仅在实验结束后给本地server_frozen_holdout.py的checks加bool转换，供后续使用；运行时旧脚本仍由已推送219a62e及冻结SHA定位。另一次本地复算v1把已重写视频相对路径的服务器manifest SHA与本机原manifest直接比较，断言失败、未评分；改为核对协议原manifest SHA和GT原始SHA后，新的v2完整复算24段次、三组所有视频/汇总指标字典与服务器完全相同。两个失败process和真实日志均保留；BURST缺pycocotools提示不影响已实际使用的CLEAR/Identity。复算控制台在工具输出，未额外伪造原日志文件。

最终归档9,323,169字节，SHA1b0dfec59cc1ed5cfa031b2632d181491e9503898305c8f99473ae3d8b2c1418；下载后重开tar逐项验证54原始文件SHA/大小。全量预测和日志本机server_results/verified_holdout_v1，49份小型收据/控制台归档analysis/gpu_holdout_v1并保留原始SHA清单，大预测/引擎不入Git。17:11:21两题事后完整性通过、107冻结文件及35原框架源无哈希差异，父进程退出、两卡计算应用为空；17:13:15再次GPU空并告知可无队友任务时关机，SSH会话已正常关闭，不再为本地整理占用服务器。主目录STATUS只追加本任务事实，其他队友修改/加密文件和旧结果均保留。

运行包basketball_D1_L2_runtime_v1.tar.gz：35运行/许可文件＋manifest/说明/验收，不含GT/视频/引擎/experiments，{release['archive_bytes']:,}字节，SHA{release['archive_sha256']}。源码为e90e070时已提交且哈希固定的候选；D1 SHA680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645、R2 SHA dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02。重开包逐文件验证后，隔离目录只复制原框架必要源和运行包，以-I启动实际prepare/reset/process_frame/finish，40帧产生357行、第二次finish空、reset清理；所有participant导入均来自隔离包、没有experiments依赖。验证真实退出0，完整命令/PID/日志在analysis/runtime_release_v1。构包命令见code/build_runtime_release.py参数和包清单；首次构包工具输出有大小/SHA，未持久化构包PID，未伪造该项。

运行包及[交付说明](篮球候选交付.md)便于队长选择，未切默认、未向平台提交。输出在视频结束flush，遵守当前官方生命周期，但不满足逐帧低延迟直播；当前明确目标为这套视频任务的完整指标与50FPS。D1遵循Ultralytics AGPL-3.0、ByteTrack/OSNet MIT，原文/来源保留。本轮整体标准已满足，不继续消耗留出调参；后续平台联合包装和隐藏集分数仍待队长按参赛流程验证，不用此轮结果保证榜单分数。
'''
    append(EXP / '实验记录.md', record)
    handoff = f'''# 篮球候选交付

2026-10-16：建议将D1_L2作为篮球交付候选。完成首次冻结留出及GPU完整验证，达到本轮预注册工作标准；官方默认入口尚未切换，平台尚未提交。

{table}

识别改善主要来自D1检测微调；L2在同样框和帧上将留出IDF1从50.91%提高到61.40%、IDSW363降到337，不增加或删除检测框。九段开发集对照见本机 `D:/Projects/AI+plan/basketball_optimization_20261016/L2_review/查看外观对照.md`。首次留出四场/八段/6000帧，所有预测封存后才读GT，未按留出调参。成绩是标准TrackEval，不能直接等同平台隐藏分；详细过程及辅助失败在[实验记录](实验记录.md)。

本地运行包：`{release['archive']}`，{release['archive_bytes']:,}字节，SHA256 `{release['archive_sha256']}`。解压后只有候选代码、两份权重、配置、许可、校验清单、运行说明与验收摘要。独立隔离实际40帧测试通过，无实验目录依赖。Git个人分支 `basketball-bytetrack-20261015` 包含全部代码与小型证据，包/大模型不进Git；运行源码冻结于3ea6640，后续e90e070包含完整CPU与GPU启动证据。

服务器也已有全部实际验证的运行文件，路径 `/mnt/storage/basketball_linyh_holdout_20261016/participant/basketball/participant/`。大权重在该目录 `weights/`：

| 文件 | SHA256 |
|---|---|
| player_basketball_D1.onnx | 680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645 |
| osnet_x0_25_basketball_v1.onnx | dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02 |

合并到原官方工程时只新增候选；同名文件先比SHA，不覆盖其他成员内容。使用官方固定环境，显式指定篮球入口：

```bash
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage/basketball_linyh_holdout_20261016/participant/basketball
python integrity.py --verify
python scripts/check_env.py
python run.py --input <输入目录> --output <新的输出目录> --solution participant.bb_tracklet_link_v1.solution:Solution --decoder gpu
```

首跑引擎构建可能数分钟，已测62.2～63.8FPS为引擎缓存可用时包含解码/跟踪/视频末尾衔接/输出的完整推理。采样GPU总占用约1601MiB，主进程RSS约1.44GiB；这些是采样值。跨视频ID局部重置；该方案视频结束统一输出，不能提供逐帧即时ID。

篮球入口不能通过全局SOLUTION直接用于乒乓球联合自测。队长需按平台联合打包要求选择篮球实现、保留乒乓球方案后执行新的联合自测，再完成平台提交。本轮未修改官方框架、默认solution或其他队友文件。D1含Ultralytics AGPL-3.0来源义务，ByteTrack/OSNet MIT，包内许可证不可删除或改称整包MIT。

原始证据：服务器 `/mnt/storage/basketball_linyh_holdout_20261016/experiments/20261016_basketball_identity_audit/runs/GPU_holdout_v1`，本机 `{ROOT.as_posix()}/server_results/verified_holdout_v1`；小型证据在 [gpu_holdout_v1](analysis/gpu_holdout_v1/verification_recovered.json) 与 [隔离运行验证](analysis/runtime_release_v1/verification.json)。服务器批次仅最终摘要序列化失败、六轮推理均0，原始失败日志保留，全部24段次评分在本地逐项复现。两次重复预测完全相同。服务器任务结束并断开，17:13确认GPU空，已提醒无其他队友任务可关机。
'''
    (EXP / '篮球候选交付.md').write_text(handoff, encoding='utf-8')
    status = REPO / 'STATUS.md'; lines = status.read_bytes().splitlines(keepends=True)
    replaced = 0
    for i, raw in enumerate(lines):
        if raw.decode('utf-8').startswith('- 篮球继续优化（2026-10-16 17:02）'):
            ending = b'\r\n' if raw.endswith(b'\r\n') else b'\n'
            lines[i] = ('- 篮球本轮优化完成（2026-10-16）：D1_L2首次冻结留出4场8段6000帧，IDF1 61.40%/标准MOTA88.16%、FN4639/FP972/IDSW337；官方B0为23.49%/30.77%、16571/17039/1158。两次RTX4090完整GPU62.2/63.8FPS，各方案重复预测严格一致，预注册门槛全过；原始输出取回SHA核对、24段次评分本地完全复现，9段开发对照和无实验目录依赖的运行包已备。六次推理退出0，批次最终摘要序列化错误原日志保留并单独恢复。服务器GPU已空、SSH已断，已提醒无队友任务可关机。默认未改、平台未提交；这不是官方隐藏分，不再按该留出调参。见[交付说明](experiments/20261016_basketball_identity_audit/篮球候选交付.md)与[实验记录](experiments/20261016_basketball_identity_audit/实验记录.md)。').encode('utf-8') + ending
            replaced += 1
    assert replaced == 1; status.write_bytes(b''.join(lines))
    readme = REPO / 'README.md'; original = readme.read_bytes(); marker = '## 篮球本机候选与外部模型'.encode('utf-8')
    assert original.count(marker) == 1
    insert = '\n\n2026-10-16最新篮球交付候选为D1_L2，首次冻结留出IDF1 61.40%/标准MOTA88.16%、RTX4090完整62.2～63.8FPS；说明、两份外部权重SHA、原服务器路径、显式运行命令及许可见[篮球候选交付](experiments/20261016_basketball_identity_audit/篮球候选交付.md)。运行包无experiments依赖，默认入口未切换、未提交平台；下方R1/R2/D1保留为历史研究资产。'.encode('utf-8')
    readme.write_bytes(original.replace(marker, marker + insert, 1))
    append(ROOT / 'findings.md', f'{at}：首次冻结8段留出D1_L2 IDF1 61.40175%、MOTA88.15682%、FN4639/FP972/IDSW337、两次63.8/62.2FPS；七门槛全过。最终JSON numpy.bool_错误保留，原封存预测24段次本地复算完全相同，无推理重跑；隔离运行包实际40帧357行通过。留出已消耗不再按它调参。')
    append(ROOT / 'progress.md', f'{at}：GPU17:00:16→17:10:17六次完整推理全部子进程0，父仅最终摘要JSON失败；54原始文件取回逐项SHA通过，49小记录归档，本地复算与独立运行包验证均完成。17:13 GPU空、SSH关闭并提醒关机。记录/README/STATUS/交付说明已更新；本次Git提交推送完成后核对远程，届时本轮目标可完成。')
    append(ROOT / 'task_plan.md', f'''{at} 最终进展：
- [x] 稀疏外观轨迹衔接，原6场cal固定；一次9段开发回归64.35/85.81，实际官方CPU完整6750帧逐字节复现。
- [x] 首次冻结8段留出六轮完整GPU，各6000帧；先封存后读GT，IDF1 61.40/MOTA88.16、FN/FP/IDSW均优于B0、四场无退化，62.2～63.8FPS。
- [x] 全量原结果取回、54文件SHA、24段次指标本地重算完全相同；JSON摘要错误原失败保留并恢复，未重跑推理。
- [x] 九段可审阅视频及35文件运行包、隔离40帧真实运行、许可/哈希/命令/资源/交付说明完成；服务器清理本任务占用且正常断开。
- [ ] 最终提交推送并核对远程，完成本轮目标；平台提交由参赛流程另行执行。
''')
    print('Recorded completed holdout evidence, isolated runtime release and handoff; defaults unchanged')


if __name__ == '__main__':
    main()
