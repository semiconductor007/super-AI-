# 当前状态与实验入口

更新：2026-10-02（Asia/Shanghai）。这里只维护当前方案与下一步，详细指标见实验记录。

- 默认入口：原官方 participant.solution:Solution；9月28日历史输出保留在 /participant/output/。
- 候选：BlurBall已完成一次8轮微调。本轮新增速度突变后处理，完整跑通15个公开视频，公开集本地复算有进展，尚未切换默认或正式提交。
- 当前任务：20261002_event_diagnosis 的诊断、候选推理与原微调对照全部完成；两次运行退出码0，无新增训练任务；本轮已在服务器建立Git历史并完成首次上传。
- 下一步：重点分析45度、90度新增误报，核对球拍触球、台外轨迹和定位跳动，再设计台面/接触事件筛选；暂不盲目续训球检测器。
- 环境：本轮再次遇到GPU设备访问EPERM/NVML错误；用户重启后双4090、CUDA和两任务官方检查通过。新GPU任务开始前仍需重新检查。
- 同步：本轮小实验已同步到本地 D:/mCloudDownload/experiments/20261002_event_diagnosis/；旧训练实验、数据与权重未同步到该本地目录。服务器Git已配置origin，历史工程快照c8c85a0和事件候选e84cffa已推送到私有仓库 semiconductor007/super-AI- 的main，远程哈希已核对一致。

## 实验入口

- 本轮：[触台事件诊断与速度突变对照](experiments/20261002_event_diagnosis/实验记录.md)，预测与运行状态在该目录 runs/。
- 预训练：[实验记录](experiments/blurball_20260929/实验记录.md)；同目录复现说明。
- 微调：[训练与评分记录](experiments/blurball_training_20260929/训练与评分记录.md)；同目录数据与训练说明、复现说明。
- 评分口径：[评分器说明](experiments/blurball_20260929/code/scoring/README.md)。

实验详细记录统一放在 experiments/，操作规则见 AGENTS.md。


## Git与认证

服务器 /mnt/storage 已是Git工作区，main跟踪origin/main。今后改动、核验及实验记录一起提交并推送，规则见AGENTS.md。数据、权重和批量输出保留在服务器，忽略规则见.gitignore。首次上传使用已登录Windows主机的临时认证，服务器未保存永久GitHub凭据；后续推送需可用登录或管理员配置的专用部署密钥，详见README.md。
