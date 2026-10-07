# 当前状态与实验入口

更新：2026-10-07（Asia/Shanghai）。这里只维护当前方案与下一步，详细指标见实验记录。

- 默认入口：原官方 participant.solution:Solution；9月28日历史输出保留在 /participant/output/。
- 候选：BlurBall epoch8＋球台epoch4＋独立轨迹支持/手腕过滤；最新仅优化姿态查询。完整公开集本地复算81.27/100（非榜单），本次53.6→59.3FPS，精度不变。显式入口participant.contact_lazy_v3.solution:Solution；默认未切换、未提交。
- 当前任务：本轮已结束。108段/15250帧实际A0输入提取、6次CPU普通后端TCN对照（各120轮）和2组补漏融合均完成；保留原A0，未切换默认入口。原GPU有2次完整与1次部分训练，默认CPU后端有1次失败，均保留并单独记录。
- 结论与后续：加入弱标的事件头确认代理F1为82.35%–87.27%，仍未超过A0的87.27%；两组融合82.76%/85.71%，都只增加误报，未采用。区间F1不是最终比赛分数。停止对这版头/这5段继续调参；下一研究先查3次漏检的上游可观测性，再准备新输入和未反复查看的评价。
- 环境：本轮两任务官方完整性/环境及Torch梯度门控通过；冻结A0提取用GPU0，最后六次头训练用CPU普通后端、姿态融合用GPU1。19:01所有计划计算结束，已提醒用户可以关机。
- 同步：准备版本d451129已同步；最终源码/记录/小型指标在本轮main提交中，实际同步以GitHub main与服务器HEAD哈希一致为准。完整结果、权重和缓存已从服务器取回本地D:/mCloudDownload，媒体/权重/批量输出不入Git。
- 费用：用户已开机，核对队友状态后执行集中任务；不自行开机、不空等标注。任务结束或长阻塞及时提醒关机，具体约定见AGENTS.md。

## 实验入口

- 完成：[TCN真实输入与弱标注对照](experiments/20261007_tcn_controlled_trial/实验记录.md)：固定划分的6次120轮对照完成，原始结果与失败运行均保存，未采用新模型。
- 完成：[事件头补漏融合](experiments/20261007_event_rule_fusion/实验记录.md)：两组等权三种子测试完成，确认代理均退步，保留A0。

- 前一阶段：[团队标注接手、复核与试验准备](experiments/20261007_team_event_pilot/实验记录.md)，154段汇入、B～E复核4/123、原稿保护、相邻事件监督/评价修正及只读对照页；8组本地机械核验通过，未训练，服务器未同步。

- 完成：[A份完整复核与评价修正](experiments/20261003_A_full_review/实验记录.md)，31/31复看、新版JSON/只读查看页及冻结模型诊断已保存；新训练收益未验证，服务器未同步。

- 最新：[标注与训练审计](experiments/20261003_annotation_training_audit/实验记录.md)，数值重放与视觉抽查、本轮结论及明确停止条件；服务器未同步。

- 最新：[A份agent初标与本地对照](experiments/20261003_A_agent_annotation/实验记录.md)，25段汇总JSON与只读查看页；本地模型公开诊断退步，未替换A0，服务器尚未同步本轮文件。
- 前轮：[agent区间试标](experiments/20261003_agent_annotation_trial/实验记录.md)，独立试标查看页与agent_proposals.json；不是旧schema-v1正式人工JSON。
- 最新：[五人标注分包与交接](experiments/20261003_team_annotation/实验记录.md)，本地交付目录D:/mCloudDownload/团队标注_20261003/；代码、小型分工和哈希入Git，视频、逐帧图和ZIP不入Git。
- 最新：[事件数据准备与原型](experiments/20261003_event_pilot/实验记录.md)，离线标注工具在同目录annotation_package/，使用说明在包内。
- 评审依据：[架构评审与实验设计](experiments/20261002_architecture_review/实验记录.md)，逐阶段诊断、全部错误案例与后续验证方案。
- 最新算法：[轨迹拟合与按需姿态查询](experiments/20261002_sg_timefit/实验记录.md)，仍为当前显式候选。
- 前轮：[独立轨迹与手腕过滤](experiments/20261002_contact_geometry/实验记录.md)，原始结果runs/full_candidate/outputs/。

- 本轮：[球台定位与台外误报过滤](experiments/20261002_table_roi/实验记录.md)，原始预测在同目录 runs/full_roi/outputs/。同次开机对照72.06/100→候选79.65/100，细节见记录。

- 前一轮：[触台事件诊断与速度突变对照](experiments/20261002_event_diagnosis/实验记录.md)，预测与运行状态在该目录 runs/。
- 预训练：[实验记录](experiments/blurball_20260929/实验记录.md)；同目录复现说明。
- 微调：[训练与评分记录](experiments/blurball_training_20260929/训练与评分记录.md)；同目录数据与训练说明、复现说明。
- 评分口径：[评分器说明](experiments/blurball_20260929/code/scoring/README.md)。

实验详细记录统一放在 experiments/，操作规则见 AGENTS.md。


## Git与认证

服务器 /mnt/storage 已是Git工作区，main跟踪origin/main。今后改动、核验及实验记录一起提交并推送，规则见AGENTS.md。数据、权重和批量输出保留在服务器，忽略规则见.gitignore。首次上传使用已登录Windows主机的临时认证，服务器未保存永久GitHub凭据；后续推送需可用登录或管理员配置的专用部署密钥，详见README.md。
