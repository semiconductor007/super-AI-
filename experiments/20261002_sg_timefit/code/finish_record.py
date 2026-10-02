"""Write the single experiment record and current handoff after verification."""
import hashlib,json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('/mnt/storage'); EXP=ROOT/'experiments/20261002_sg_timefit'

def read(path):return json.loads(path.read_text())

def main():
    r=read(EXP/'analysis/full_comparison.json')
    assert (EXP/'logs/full.exit_code.txt').read_text().strip()=='0'
    assert r['lazy']['scores']['accuracy_out_of_75']>=r['control']['scores']['accuracy_out_of_75']
    assert r['numerical_comparison']['event_video_frame_sets_equal']
    assert r['lazy']['performance']['primary_fps']>r['control']['performance']['primary_fps']
    audit=read(EXP/'analysis/official_original_hash_check.json')
    assert audit['original_files']==68 and not audit['changed'] and not audit['missing']
    c=r['control']; n=r['lazy']; p=r['pose_scheduling']; numeric=r['numerical_comparison']
    started=read(EXP/'analysis/input_provenance.json')['started_at']
    ended=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    speed=(n['performance']['primary_fps']/c['performance']['primary_fps']-1)*100
    reduction=(1-p['new_frames']/p['old_frames'])*100
    record=f'''# 轨迹平滑、局部拟合与按需姿态查询实验

## 结论与范围

2026-10-02，Codex 在服务器 /mnt/storage 执行；开始 {started}，完成 {ended}。基于 main 的 1b1322d0a9f604d5eff430e038e9b2419f1fbc34。初始已有 experiments/20261002_event_diagnosis/实验记录.md 的未提交删除，旁边存在 .enc；本轮保留该状态，没有暂存、恢复或处理该文件，原因未知。

本轮没有训练，没有更换球、球台或姿态模型。SG 平滑和局部二次拟合排序均降低公开集精度，不采用。采用按需姿态查询作为新的显式候选：落点帧集合相同、判分相同，完整推理从 {c['performance']['primary_fps']} 提到 {n['performance']['primary_fps']} FPS（本次约 {speed:.1f}%）。原官方默认 solution.py 未切换，尚未正式提交。

所有评分是 15 段公开视频上的独立本地复算，不是官方隐藏榜单。公开集参与结构选择，不是留出集；不能据此声称泛化精度提高。匹配细节仍沿用既有评分器说明，包括帧±1、50像素和忽略点处理的本地假设。

## 从队友总结中提取的内容

输入快照：inputs/算法改进路线与团队协同方案.md，SHA256 c594cba4e6f1a0518d8b89d9a83db9c8955a57b461fbb90833d49ed06d878f8d。原文是待验证的思路，不能作为已有实验成功的证据。采用一次一项结构变化、真实帧间隔、保留原始落点坐标/帧、逐角度比较、保留中间轨迹和完整计时。

当前主线已经有球台与手腕过滤，因此从上一轮强候选 v2 出发。没有重新以较弱官方模型作为主线；BlurBall 已按原帧对齐，不套用队友参考模型的 fid-1。没有扫 SG 窗口/阶数，没有把 SG、Kalman、RANSAC 同时叠加，没有新增重复的全局 changes.md。多视角没有同步和标定证据，暂不构建3D；深度事件网络也需要先补触台标注和内部划分。

## 固定资源与修改边界

- 球模型：BlurBall epoch8，内层 weights/table_contact/ball_epoch8.pth，SHA256 5124f94424987454f2f4b4db9c541542c35bc93c774379e7073de76844752c20。
- 球台模型：SSDLite epoch4，table_epoch4.pth，SHA256 484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f。
- 姿态：COCO KeypointRCNN，keypoints_coco.pth，SHA256 fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926；官方上游 https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth。预训练与比赛数据重叠未知。

本轮只引用上一轮已打包权重，具体大小/哈希见 analysis/frozen_weights.json，来源与训练过程见 20261002_contact_geometry 和既有训练记录。v2 配置冻结 SHA256 e19943d47bbd02852a7a2d2f724107e131d74317615c84f6745c2cbd789502df；新候选准备时核对该哈希。

新增模块位于 participant/pingpang/participant/trajectory_fit_v3/（被否决的隔离算法）和 contact_lazy_v3/（当前候选）；配置位于同层 configs/contact_lazy_v3.json。运行依赖只引用内层 v2 模块和权重，没有引用 experiments/。篮球同名 contact_lazy_v3.solution 转接原官方 Solution。官方 core、运行脚本、默认入口、验证/完整性文件及原数据模型均未改；原ZIP全部68个文件逐字节SHA256一致，见 analysis/official_original_hash_check.json。

## 三项固定对照

### 1. SG 五帧、二阶、只平滑 y：否决

固定真实帧范围±2、至少4个原始观测，用真实 frame_id 拟合二阶最小二乘，不把缺失帧压缩成等间隔点索引；跨段不平滑，支持不足或端点回退原始值。候选与轨迹支持在滤后 y 上判断，输出仍为原始 frame/x/y。基础 SG 思想参考 [SciPy 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html)，实现使用已有 NumPy，没有安装 SciPy。

合成验证保留二次轨迹、原始坐标及强触台，但弱触台样例由1个事件变为0个，显示可能抹平转折。历史轨迹/球台缓存复用，新增候选帧补跑姿态。与原完整 v2 输出逐点回放一致后，再进行 SG 对照。

准确率分由56.266057/75降到54.195130/75；TP/FP/FN 72/29/20 →70/32/22。0°/45°/90° F1 均下降。原参数不动，未继续扫参数。证据：experiment_plan.json、analysis/synthetic_cases.json、cached_sg_comparison.json、new_pose_coverage.json，以及 runs/cached_sg5/。缓存复算只讨论精度，不计作完整FPS。

### 2. 连续分段二次拟合，仅替换候选排序：否决

不使用SG、不变候选集合/阈值/手腕规则/输出坐标。真实帧范围±4，每侧至少3个原始观测，比较单条二次曲线与共享接触点、两侧独立速度/曲率的二次曲线；BIC式复杂度惩罚得到排序证据，不称为校准概率。短轨迹或秩不足回退原排序。合成样例偏好真实转折，实际公开集却降低准确率。

准确率分56.266057 →53.568456/75，TP/FP/FN 72/29/20 →69/32/23；45°小幅改善，0°与90°下降，整体否决。候选集合逐段核对不变，缓存姿态不需补推理。证据：quadratic_experiment_plan.json、analysis/quadratic_synthetic.json、candidate_set_check.json、cached_quad_comparison.json、runs/cached_quad_rank/。

### 3. 按需查询手腕：采用显式候选

保持 v2 事件规则与分数，从高分到低分处理候选。已被确认保留的高分落点会抑制6帧邻域内的低分候选，这些候选不再查询姿态。被手腕否决的候选不能抑制后面的候选。查询以4帧小批次执行，同批中的后续候选可能仍有少量无效查询。

固定原姿态结果时，这一调度与“全查姿态再NMS”严格等价；15段历史回放全部逐点相同，270次姿态查询降到144次。高分手腕否决不能阻塞低分真触台的合成案例也通过。证据：lazy_experiment_plan.json、analysis/lazy_equivalence.json、code/check_lazy_equivalence.py。

随后以同次开机、新输出目录分别完整运行原 v2 与新候选，没有把缓存轨迹计时冒充推理。真实推理改变模型批次和计算顺序，不能保证浮点输出完全相同：此次两次完整运行的103个 video/frame 落点一致，坐标最大相差 {numeric['max_coordinate_difference_pixels']:.4f} 像素；预测JSON行不是逐字相等。该差异未改变匹配、各角度评分或总分。实时查询数141与历史缓存144的区别，也说明实际候选有浮点变化；不能声称所有未知输入都经过等价验证。

## 完整官方流程结果

| 指标 | 本次完整 v2 对照 | 按需查询候选 |
| --- | ---: | ---: |
| 完整处理视频/帧 | 15 / 2109 | 15 / 2109 |
| 预测落点 | 103 | 103 |
| TP / FP / FN | 72 / 29 / 20 | 72 / 29 / 20 |
| 精度分 /75 | 56.266057 | 56.266057 |
| 性能分 /25 | 25 | 25 |
| 本地复算总分 /100 | 81.266057 | 81.266057 |
| 准备 / 秒 | {c['performance']['prepare_sec']} | {n['performance']['prepare_sec']} |
| 推理 / 秒 | {c['performance']['infer_sec']} | {n['performance']['infer_sec']} |
| 总耗时 / 秒 | {c['performance']['total_sec']} | {n['performance']['total_sec']} |
| 官方运行状态记录的推理FPS | {c['performance']['primary_fps']} | {n['performance']['primary_fps']} |
| 含准备的端到端FPS | {c['performance']['end_to_end_fps_including_prepare']:.2f} | {n['performance']['end_to_end_fps_including_prepare']:.2f} |
| 姿态查询帧数 | {p['old_frames']} | {p['new_frames']} |
| 姿态查询耗时 / 秒 | {p['old_seconds']:.3f} | {p['new_seconds']:.3f} |

本次真实姿态查询减少 {reduction:.1f}%，但完整推理提升约{speed:.1f}%，因为检测、解码与球台模型等开销仍在。精度没有提升；收益是运行更快且满性能分的余量增加。逐视频、逐角度和GPU峰值分配/保留显存见各输出的评分CSV、score.json、diagnostics/*_events.json，汇总见 analysis/full_comparison.json。一次顺序运行的耗时受机器负载影响，不外推稳定百分比。

## 环境、失败项与官方核验

本轮开始前出现 CUDA 不可用 / NVML Unknown Error，尚未开始GPU推理；保留 preflight.log、analysis/preflight_20261002_224339.json、preflight_20261002_224448.json。CPU组件分析继续保存到 runs/cpu_sg_component/。用户关机再开机后两张4090恢复，最终两任务官方环境检查全部通过（analysis/preflight.json）。没有修改驱动、容器权限或固定依赖。

环境：torch2.1.2+cu118、numpy1.26.4、TensorRT8.6.1、ORT1.18.1、OpenCV4.11.0，双4090。控制运行使用原乒乓球 run.py，新候选使用未修改的 run_all.sh 完成两任务，完整性、环境与格式检查均通过；篮球13276框，0格式错误。篮球沿用同TensorRT/GPU/原ONNX哈希的上一轮参考引擎缓存，新目录复用的是缓存文件，原脚本未修改；本次准备不代表首次引擎构建耗时，首次构建成本见前轮记录。

后台完整运行 PID1517，日志 logs/full_driver.log、full_control.log、full_lazy_joint.log，退出码 logs/full.exit_code.txt=0；SSH断开不会代表完成，本轮核对实际退出码和完整 run_status。官方 run_status 时间为UTC样式无时区，14:54:58对应北京时间22:54:58，记录开始结束用Asia/Shanghai。

## 复现与获取输出

三个权重和官方视频已就绪时，用新的目录执行：

```bash
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage/participant
SOLUTION=participant.contact_lazy_v3.solution:Solution TABLE_CONTACT_MODE=independent_wrists bash run_all.sh input /mnt/storage/experiments/20261002_sg_timefit/runs/NEW_REPRO/outputs
```

NEW_REPRO需替换为新的运行标识。不复用已有输出覆盖历史。code/run_full.sh 是本次单次对照辅助脚本，拒绝覆盖已存在完整状态。prepare_experiment.py 等一次性脚本同样不应重复覆盖本次输入和记录。独立精度/评分脚本只读取结果，详见 code/collect_results.py 和既有评分器README。

本次候选预测：runs/full_lazy/outputs/pingpang/predictions.jsonl；完整状态：同目录run_status.json；比分：score.json；篮球结果：runs/full_lazy/outputs/basketball/。对照：runs/full_control/outputs/。所有日志、原始轨迹/姿态、失败输出保存在本实验目录，未删除。

代码、配置、唯一实验记录、小型指标与状态提交Git；模型、视频、缓存、日志和批量预测按原忽略规则留服务器。完成后将本轮代码/证据/预测同步到Windows D:/mCloudDownload 同结构路径，delivery_manifest.json记录文件哈希，delivery.archive_receipt.json记录本地校验；不下载权重和引擎。

## 下一步

保留按需查询作为显式候选与 v2 作精度对照。下一次准确率改进优先建立人工触台内部留出集，重点查0°遮挡、近手腕与球台定位回退，区分模型漏球和事件错误。不要在这15段公开开发视频继续扫一大批阈值。默认切换和平台实际提交仍待用户明确推进，并按方式一平台入口要求验证。
'''
    (EXP/'实验记录.md').write_text(record)
    source_paths=[]
    for folder in [ROOT/'participant/pingpang/participant/contact_lazy_v3',ROOT/'participant/pingpang/participant/trajectory_fit_v3',ROOT/'participant/basketball/participant/contact_lazy_v3',EXP/'code']:
        source_paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.sh'))
    source_paths.append(ROOT/'participant/pingpang/participant/configs/contact_lazy_v3.json')
    (EXP/'analysis/source_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)},indent=2))
    status=(ROOT/'STATUS.md').read_text()
    lines=status.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('- 候选：'):lines[i]='- 候选：BlurBall epoch8＋球台epoch4＋独立轨迹支持/手腕过滤；最新仅优化姿态查询。完整公开集本地复算81.27/100（非榜单），本次53.6→59.3FPS，精度不变。显式入口participant.contact_lazy_v3.solution:Solution；默认未切换、未提交。'
        if line.startswith('- 当前任务：'):lines[i]='- 当前任务：20261002_sg_timefit 已完成；SG与二次拟合精度下降，保留为否决实验，采用按需姿态查询。'
        if line.startswith('- 最新：'):lines[i]='- 最新：[轨迹拟合与按需姿态查询](experiments/20261002_sg_timefit/实验记录.md)，本次结果runs/full_lazy/outputs/；源码哈希、失败对照和完整精度/速度证据见记录。\n- 前轮：[独立轨迹与手腕过滤](experiments/20261002_contact_geometry/实验记录.md)，原始结果runs/full_candidate/outputs/。'
    (ROOT/'STATUS.md').write_text('\n'.join(lines)+'\n')
    readme=(ROOT/'README.md').read_text()
    before='先阅读 experiments/20261002_contact_geometry/实验记录.md。当前显式入口是participant.table_contact_v2.solution:Solution，运行代码位于各任务内层participant/table_contact_v2/；乒乓球配置位于participant/pingpang/participant/configs/table_contact_v2.json，三个权重位于同层weights/table_contact/，来源和SHA256见该实验analysis/packaged_weights.json。篮球同名入口转接原官方参考Solution。'
    after='先阅读 experiments/20261002_sg_timefit/实验记录.md。当前显式入口为participant.contact_lazy_v3.solution:Solution，按需姿态查询继承内层table_contact_v2模块与三个原有权重，不需要experiments/作为运行依赖。新配置为participant/pingpang/participant/configs/contact_lazy_v3.json，冻结v2配置哈希；三个权重位于同层weights/table_contact/，来源和SHA256见上一轮20261002_contact_geometry/analysis/packaged_weights.json。本轮没有训练或更换模型。篮球同名入口转接原官方参考Solution。'
    assert before in readme
    (ROOT/'README.md').write_text(readme.replace(before,after))
    agents=(ROOT/'AGENTS.md').read_text()
    before='table_contact_v2在篮球内层同名包转接原参考Solution'
    assert before in agents
    (ROOT/'AGENTS.md').write_text(agents.replace(before,'table_contact_v2和contact_lazy_v3在篮球内层同名包转接原参考Solution'))
    (EXP/'analysis/adoption.json').write_text(json.dumps(dict(completed_at=ended,adopted='participant.contact_lazy_v3.solution:Solution',rejected=['sg5','quad_rank'],accuracy_improved=False,full_run_speedup_percent=speed,official_default_changed=False,submitted=False,public_development_only=True),indent=2))
    print('Final experiment record, current handoff and source hashes written')

if __name__=='__main__':main()
