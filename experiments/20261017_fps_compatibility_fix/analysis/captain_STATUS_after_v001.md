# 队长号提交实例当前状态

实际实例：SuperIntelligence，SSH端口58299，方式一。实例电源保持，由用户操作平台上传与提交。

## 当前工程

真实 /participant 已部署 gap_v002_fps_compat_v001，只移除新增的固定25fps/1080p准入异常；模型、权重、官方框架及后处理保持。包SHA c65c5d7169da7f10465d3ffe7c31772047d4e3ea04a9ca83116cccc96543305f。

已通过的官方原版整体保留在 /opt/official_original_before_fps_compat_v001，旧V002仍在 /opt/gap_v002_20261016/participant_before_official_diag_v001。不得清理或混作当前默认。

## 自测结果

7个官方阶段退出0：两题integrity/environment、原run_all.sh完整联合、两题check_solution。乒乓球15段/2109帧/49.0FPS、篮球2段/1500帧/71.3FPS，格式和视频覆盖通过。

初始辅助脚本的跨缓存逐点比较failed已保留；同一新引擎下原V002与实际修复版完全相同，补充对照及最终取证退出0。不能把辅助比较的failed当作官方推理失败，也不能删掉原记录。

公开集本地复算：实际联合84.681740分，精度60.171536分；修复版两次同缓存为84.583781/85.171536。非隐藏集分数、无新训练或参数调整。

详细记录：experiments/20261017_fps_compatibility_fix/实验记录.md。
关键证据：analysis/acceptance_summary.json、analysis/public_local_scores_v001.json及runs/finalization_v001/run_status.json。
291文件证据已取回Windows并逐SHA核验，原版68文件/V002135文件备份均核验保留。

## 交接

当前所有本轮计算已完成。网页上原有“上传成功”不是本次新镜像的成功证明；用户需重新上传当前实例，待成功后再提交。agent没有点击重新上传、关机或正式提交。用户要求保留开机，避免再次排长队。

154段小模型线独立暂停在确认组采集之前，未接入当前参赛包；旧训练实例是58340，不与本机混用。
