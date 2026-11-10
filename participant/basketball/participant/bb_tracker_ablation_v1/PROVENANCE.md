# 来源与变更

本目录byte_tracker.py复制自保留的bb_bytetrack_v1/byte_tracker.py；其上游为FoundationVision/ByteTrack提交d1bf0191adff59bc8fcfeaa0b33d3d1642552a99（MIT），许可见../bb_bytetrack_v1/LICENSE。原文件和上游来源记录未修改。

仅增加：检测索引/当前原始框随关联传递，供输出原始框和归因；检测阶段调试记录；可独立配置的新轨迹门槛。关联、Kalman内部状态、确认/重激活/删除/去重保持原逻辑。使用原包Kalman、matching、BaseTrack，全部位于参赛者运行区域，无experiments依赖。

reference=.7出生门槛/Kalman输出（要求与原C1逐字节一致）；raw_box=.7/原始关联框（要求逐帧身份及内部状态与reference一致）；lower_birth=.6/Kalman输出（只改出生门槛，高分关联>.6、低分与确认规则不变）。不含两因素组合。输出调试只用于缓存实验，完整CPU/GPU速度需另测。
