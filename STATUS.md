# 当前状态与实验入口

更新：2026-10-07（Asia/Shanghai）。这里只维护当前方案与下一步，详细指标见实验记录。

- 默认入口：原官方 participant.solution:Solution；9月28日历史输出保留在 /participant/output/。
- 候选：BlurBall epoch8＋球台epoch4＋独立轨迹支持/手腕过滤；最新仅优化姿态查询。完整公开集本地复算81.27/100（非榜单），本次53.6→59.3FPS，精度不变。显式入口participant.contact_lazy_v3.solution:Solution；默认未切换、未提交。
- 当前任务：用户授权开始真实检测器输入的TCN对照。本地代码、固定标签与后台门控已准备，9组机械检查通过；服务器已开机并于17:48连接，队友目录与24份既有运行源码核对完成，未发现新训练/算法；实际训练/提取0次。开发/确认按预先最短规则复看9段，1261帧83候选48未知帧；仍为agent代理，无独立人工GT。B～E累计12段整段复核（23复用上轮），原稿保留。
- 结论与后续：保留A0。准备集中提取108段A0真实球/球台输入，再比较C/E主标与加A/B/D弱标两臂×3种子，共6次TCN训练。开机后先跑官方检查及Torch梯度烟测，失败停止。预计30–60分钟，未经实测；输入提取/训练尚未运行，收益未知。具体命令、输出和停止条件见当前实验记录。
- 环境：上次服务器运行曾通过GPU/官方检查；本轮17:48两张4090可见、无GPU任务；官方完整性/环境门控尚待执行。
- 同步：本轮通过Windows仓库镜像记录代码、配置、标注快照及小型核验材料；原媒体和大权重不入Git，服务器未同步。远程同步以main提交哈希核验为准。
- 费用：用户已开机，核对队友状态后执行集中任务；不自行开机、不空等标注。任务结束或长阻塞及时提醒关机，具体约定见AGENTS.md。

## 实验入口

- 当前：[TCN真实输入与弱标注对照](experiments/20261007_tcn_controlled_trial/实验记录.md)，固定9段完整背景代理复核、99段训练（C/E36＋弱标63）、108段A0提取和6次TCN训练脚本已准备；本地核验通过，服务器执行与收益仍未知。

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
