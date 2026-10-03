# 当前状态与实验入口

更新：2026-10-03（Asia/Shanghai）。这里只维护当前方案与下一步，详细指标见实验记录。

- 默认入口：原官方 participant.solution:Solution；9月28日历史输出保留在 /participant/output/。
- 候选：BlurBall epoch8＋球台epoch4＋独立轨迹支持/手腕过滤；最新仅优化姿态查询。完整公开集本地复算81.27/100（非榜单），本次53.6→59.3FPS，精度不变。显式入口participant.contact_lazy_v3.solution:Solution；默认未切换、未提交。
- 当前任务：五人分包已交付。用户已初标5段并指出04__04_004的完全遮挡无法定位；应用户要求，本地agent逐帧试标该段196帧，独立列出20个区间候选（10触台、10击球），其中7条上下文推断、13条有画面／运动支持，全部未批准训练。没有改原包、草稿或官方代码；未收到用户这5段的导出，尚未比较一致性。A1仍未训练；服务器保持关机。
- 下一步：先查看agent试标质量，再决定是否采用agent初标＋人工复核。完全遮挡不猜精确帧，第一轮可屏蔽不可靠区间，是否使用区间弱监督另做对照；旧五份工具暂不支持这种宽区间试标，不直接导入。训练前仍需来源划分、争议处理与留出比较。
- 环境：本轮双4090、CUDA及两任务官方环境/完整性检查正常；新GPU任务前仍需检查。
- 同步：本轮Git同步范围为代码、配置、实验记录和小型指标；原始结果另打包到本地，大权重和数据留在服务器。远程同步以main提交哈希核验为准。
- 费用：需要服务器时先说明用途和预计时长，请用户开机；任务结束或长阻塞及时提醒关机。当前不请求开机，具体约定见AGENTS.md。

## 实验入口

- 最新：[agent区间试标](experiments/20261003_agent_annotation_trial/实验记录.md)，独立试标查看页与agent_proposals.json；不是旧schema-v1正式人工JSON。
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
