# contact_pair_v001 独立候选

完整工程源码：`versions/v001/participant/`。本轮结果与限制见[实验记录](实验记录.md)。

**新增入口是 `participant.contact_pair_v001.solution:Solution`。默认 `participant.solution:Solution` 仍是父版，不能把直接上传本目录等同于已提交新算法。** 本候选没有部署到队长提交实例或旧实例的共享默认工程。

141个运行文件及SHA在`analysis/build_receipt.json`。Git只保存源码和紧凑记录；四个乒乓球原模型、篮球原模型、一个新head及原依赖ZIP按`EXTERNAL_ASSETS.json`的路径/大小/SHA恢复。新head实际来源是旧服务器`/mnt/storage/experiments/20261016_event_verifier/runs/pilot_v001_pilot/temporal_best.pth`，46,226字节，SHA `f1b123e6fb5ac2f5468a39591292d592415bc1f666fce84dea39a30c691268b8`。不需要联网下载，不需要154段标注文件作为推理输入。

旧实例的完整运行入口（拒绝覆盖已存在的`runs/full_v001`；原运行已完成，勿重复启动）：

```bash
cd /mnt/storage
source competition_setup/env.sh
python experiments/20261018_event_selector_integration/code/run_server.py
```

这是有限自测辅助入口，负责资源/官方环境检查、资产回填、原版与候选各一次完整推理及同流核验，不是最终参赛工程的外部依赖。最终推理只依赖各任务内层participant内的文件、相应权重及官方固定环境。

实际完整结果在`runs/full_v001/public_scores.json`：公开集本地精度60.171536→61.490217/75；候选本批49.6FPS、86.294299/100。`candidate_same_stream_parent`只算精度，无独立测速和总分。不能据此宣称隐藏集成绩、固定超过50FPS或未知数据绝无回退。

原始视频、GT、特征、权重和批量预测不进Git。取回的原始证据包在本地/旧服务器`delivery/full_v001_results.tar.gz`，2,136,927字节，SHA `46f3668a8e4c9dc4be4d9724e281404cdad2d3ce812e164c346fcf439eb5b5cf`；116载荷文件逐SHA验证。参赛输入仍按官方方式提供，不能把此证据包或小型源码传输包作为平台参赛镜像。
