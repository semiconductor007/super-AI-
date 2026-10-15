# 灰度结构确认G3

候选入口：`participant.bb_scene_confirm_v1.solution:Solution`。A检测/跟踪每帧继续更新；原RF与新灰度结构线性模型同时投关闭票、连续3帧才屏蔽返回结果。任一模型不再同意就立即恢复，跨视频重置。无GT、比赛名、帧号、缓存或实验目录推理依赖，sklearn/joblib只用于离线训练。

内层participant/weights需有原player.onnx、G1的scene_gate_v1.npz和新增scene_confirm_v1.npz。新增文件4151字节，来源/本地路径/SHA见model_card.json；原权重不覆盖，大权重不放Git。克隆代码后需复制并核对文件或按实验记录重新准备数据训练，不能只有代码就直接运行。

G3在9段已用于开发的视频上，恢复G1误删的210个人次，相对A不增加FN并少890个空GT误输出；但比G1放回2976个标准FP，标准总指标更低。保留为保守候选，不切换默认。训练侧离场零误关校准、开发侧观察到零误关均不是对新比赛的保证；可能出现门控开关闪烁，未根据dev追加平滑调参。

完整复现、失败阈值方案G2、评分边界见仓库`experiments/20261015_basketball_scene_gate_safe/实验记录.md`。本轮没有GPU、整集完整检测、内部留出或平台测试。
