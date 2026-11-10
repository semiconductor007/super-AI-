# 来源与改动

复制保留的bb_tracker_ablation_v1/byte_tracker.py，再增加第二关联前的候选轨迹观测、可选的短失联低分续接。沿用FoundationVision/ByteTrack d1bf0191adff59bc8fcfeaa0b33d3d1642552a99（MIT），许可见../bb_bytetrack_v1/LICENSE。

仅在正常第二关联后，以未被使用的低分检测框，续接失联不超过3帧的Lost旧轨迹。要求预测inclusive IoU≥.5，双方有效候选都唯一；不新建低分轨迹、不降低出生门槛、不修改高分关联或确认规则。禁用时必须与C1逐字节一致。不是声称上游设计有bug，也不保证本数据上有收益。
