# 当前状态与实验入口

更新：2026-10-08（Asia/Shanghai）。详细指标和证据见实验记录。

- 默认入口：原官方participant.solution:Solution，未切换、未向平台提交；9月28日历史输出保留。
- 公开开发诊断候选（泛化待验证）：participant.contact_rank_v4.solution:Solution。规则根据已查看的公开错误设计；本地复算81.27→85.80/100、54.1FPS仅证明已用开发数据的结果和运行速度，不作为最终方案采用依据。
- 保留对照：participant.contact_lazy_v3.solution:Solution，同次开机59.7FPS、81.27/100；球epoch8/台epoch4/COCO姿态权重不变。
- 内部回归：9段重复agent代理；旧“确认”5段87.27%持平，开发4段78.57%→71.43%（08__08_003退步1个TP）；不追加特例调参，详细失败样例保留。
- 活动任务：用户因额度要求暂停至明天。重启后full_v2原方案6/6完成，共20525帧、512合法预测，0失败/跳过/CPU回退；候选未启动。冻结方案不变，训练0次；本实验累计GPU推理启动2次（1次失败、1次完整原方案），暂无完整成对精度比较。
- 费用：full_v2原方案总计232.5秒，推理229.4秒/89.5FPS。原方案完成后按用户要求停止调度器，worker及GPU计算任务均已退出；用户可以关机，明天准备好再开机。
- Git：前轮失败记录f61797c已核对GitHub、本地与服务器一致，此前推送错误已恢复；暂停与回收记录随后提交，保留队友旧文件状态。
- 下一步：明天先本地核对暂停收据、37份输出及冻结评价；用户开机后重新官方检查/输入身份核验，仅跑候选到新目录，并与full_v2/control配对。若需速度确认，明确跨开机测量限制，再决定是否追加同次开机对照；不自动重跑原方案或修改规则。默认入口未切换。

## 实验入口

- 当前：[外部剩余六段固定对照](experiments/20261007_external_batch/实验记录.md)：full_v1失败保留；full_v2原方案完整完成，按用户要求暂停，候选待明天。

- 当前：[数据使用审计与外部对照准备](experiments/20261007_data_usage_audit/实验记录.md)：154段历史使用核验及冻结外部试测完成；净多对1次，样本不足以选择最终方案，默认未切换。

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
