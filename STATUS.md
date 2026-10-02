# 当前状态与实验入口

更新：2026-10-02（Asia/Shanghai）。这里只维护当前方案与下一步，详细指标见实验记录。

- 默认入口：原官方 participant.solution:Solution；9月28日历史输出保留在 /participant/output/。
- 候选：BlurBall球检测器沿用epoch8；新增球台定位与台外事件过滤，完整跑通15个公开视频，本地复算54.65/75、总分79.65/100（非官方榜单），尚未切换默认或正式提交。
- 当前任务：experiments/20261002_table_roi/ 已完成一次12轮球台框训练、缓存对照、完整推理及同次开机对照；未继续训练球检测器。
- 下一步：用平台方式一验证该候选；优先处理台内球拍/顶点误报、2段球台定位回退，建立人工触台标签的内部留出验证；避免反复在公开视频调参。
- 环境：本轮再次遇到GPU设备访问EPERM/NVML错误；用户重启后双4090、CUDA和两任务官方检查通过。新GPU任务开始前仍需重新检查。
- 同步：前一轮小实验已同步到本地 D:/mCloudDownload/experiments/20261002_event_diagnosis/；旧训练实验、数据与权重未同步到该本地目录。服务器Git已配置origin，历史工程快照c8c85a0和事件候选e84cffa已推送到私有仓库 semiconductor007/super-AI- 的main，远程哈希已核对一致。

## 实验入口

- 本轮：[球台定位与台外误报过滤](experiments/20261002_table_roi/实验记录.md)，原始预测在同目录 runs/full_roi/outputs/。同次开机对照72.06/100→候选79.65/100，细节见记录。

- 前一轮：[触台事件诊断与速度突变对照](experiments/20261002_event_diagnosis/实验记录.md)，预测与运行状态在该目录 runs/。
- 预训练：[实验记录](experiments/blurball_20260929/实验记录.md)；同目录复现说明。
- 微调：[训练与评分记录](experiments/blurball_training_20260929/训练与评分记录.md)；同目录数据与训练说明、复现说明。
- 评分口径：[评分器说明](experiments/blurball_20260929/code/scoring/README.md)。

实验详细记录统一放在 experiments/，操作规则见 AGENTS.md。


## Git与认证

服务器 /mnt/storage 已是Git工作区，main跟踪origin/main。今后改动、核验及实验记录一起提交并推送，规则见AGENTS.md。数据、权重和批量输出保留在服务器，忽略规则见.gitignore。首次上传使用已登录Windows主机的临时认证，服务器未保存永久GitHub凭据；后续推送需可用登录或管理员配置的专用部署密钥，详见README.md。
