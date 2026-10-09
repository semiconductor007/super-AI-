# 当前状态与实验入口

更新：2026-10-09（Asia/Shanghai）。详细指标和证据见实验记录。

- 默认入口：原官方participant.solution:Solution，未切换、未向平台提交；9月28日历史输出保留。
- 未采用候选：participant.contact_rank_v4.solution:Solution，公开开发复算曾81.27→85.80/100；原“外部F1门槛失败”选型证据已因标签覆盖不完整撤回。保留代码、输出与内部回归，默认未切换，尚无可靠完整外部F1结论。
- 保留对照：participant.contact_lazy_v3.solution:Solution（A0），本轮公开pooled触台F1 75.00%；已标外部210个事件子集召回153/210，不能冒充全片召回或F1。
- 内部回归：9段重复agent代理；旧“确认”5段87.27%持平，开发4段78.57%→71.43%（08__08_003退步1个TP）；不追加特例调参，详细失败样例保留。
- 本地进度：固定六段各20秒的两遍连续视觉复核完成；五段无未决，共60有效触台和3忽略点。test3约40.41秒擦边分类仍未确定，用户暂缓人工复核。窗口评价程序20项检查通过；完整六段GT与新三组成绩尚未生成。
- 费用：用户要求做到需要服务器之前停，当前无SSH、GPU推理/训练0次，无需开机；本轮只读本机数据与小型来源JSON。
- Git：标签审计82cf4cb已核对Windows镜像与GitHub；本轮恢复入口、契约、来源核查及记录在Windows提交推送。服务器HEAD仍f61797c，本轮没有连接，下次实际GPU任务前再同步。
- 接手停点：用户因额度明确要求暂停。详细事件账本、原生帧与坐标证据已保存。下一次先为五个无未决窗口准备明确100秒局部评价契约，绑定原六段计划及test3排除理由，冻结后复算已有三组预测；全六段结论仍待擦边裁定。无需服务器，不能称已有修正成绩，不要求用户返工154段。

## 实验入口

- 暂停：[连续窗口复核与评价](experiments/20261009_continuous_review/实验记录.md)：六段两遍查看、逐事件坐标与证据、20项评价检查；五段可准备局部对照，test3一处未决，全六段分数未完成。

- 准备完成、GT待复核：[评价恢复与固定材料](experiments/20261008_evaluation_recovery/实验记录.md)：不完整GT自动拒绝F1、子集召回重报、扩展作者标签核查及120秒只读准备页。

- 完成：[外部标签覆盖审计与纠正](experiments/20261008_external_label_audit/实验记录.md)：8组原生帧抽查，5组可见未标注桌面反弹，3组不用于证明；不计算修正高分，只撤回无效选型证据。

- 完成：[官方与微调检测器基础对照](experiments/20261008_detector_foundation/实验记录.md)：推理、速度、参数关系和公开回归有效；外部全片F1与门槛已撤回。

- 已纠正：[外部剩余六段固定对照](experiments/20261007_external_batch/实验记录.md)：原全片F1及失败门槛因未标注触台撤回；运行与原始输出保留。

- 已纠正：[数据使用审计与外部对照准备](experiments/20261007_data_usage_audit/实验记录.md)：同来源全片F1不再用于选型；test2完整覆盖尚待单独核验。

- 当前：[手腕证据参与候选排序](experiments/20261007_candidate_rank/实验记录.md)：完整官方流程与重复9段回归完成；公开开发复算+4.53，54.1FPS，泛化未验证。预设诊断门槛不足以选择最终方案；默认未切换。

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
