# 原三通道版部署

[channel_table_platform_stage_v001.zip](runs/channel_stage_v001/channel_table_platform_stage_v001.zip)，258,573,482 字节，SHA256 `ac193629c019237544133081c83ad5093ac66b0ffaca5338c22350d69cff316b`。

解包得到完整 `participant/`。乒乓球默认入口指向原三通道 `participant.table_guard_v001.channel_solution:Solution`，使用原 121 段部署权重与原特征代码。篮球使用官方原版。封存底座 196 项和官方公开集 21 项逐一校验，只有乒乓球内层默认入口改变。ZIP 的 217 个成员 CRC、两任务官方完整性及默认入口导入均通过。[打包核验](runs/channel_stage_v001/package_check.json)

按[平台部署与双任务自测步骤](../20261109_deadline_visual_release/visual_platform.md)操作，使用本页的原三通道 ZIP 部署系统盘 `/participant`。以默认入口运行 `run_all.sh`，确认乒乓球 15 段 2,109 帧、篮球 2 段 1,500 帧全部通过，再上传大赛镜像并在比赛作品页选择该镜像提交。

2026-11-10，队长号系统盘已部署并通过公开联合自测。乒乓球原三通道推理62.9 FPS、公开集本地复算88.31分，篮球官方原版通过。镜像上传和作品测评由用户操作。[队长号验收记录](../20261110_captain_channel_selftest/实验记录.md)
