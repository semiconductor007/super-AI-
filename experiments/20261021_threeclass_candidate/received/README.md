# 2026-10-20 三项联合实验交付

先读 [推荐候选与可信度.md](推荐候选与可信度.md)。详细过程、失败原因与实际命令在 [实验记录.md](实验记录.md)。

**推荐原3D流程＋三分类兜底：公开本地86.49→87.87分，误报25→16，同时正确触台80→78；完整速度约50–51FPS。** 六次完整GPU推理已结束，未训练，未切换默认或上传比赛。

## 文件用途

- `overlay/`：新增参赛代码，原父版144项运行文件保持原样。
- `runtime_manifest.json`：完整候选153项代码、模型和依赖的SHA。
- `public_input_manifest.json`：15个公开视频及manifest/GT共17项SHA。
- `code/restore_runtime.py`：从用户已有原始v002交接包＋overlay恢复完整候选，可选择同时恢复公开输入；拒绝覆盖旧目录。
- `code/run_server_comparison_v002.py`：官方匹配GPU环境下的显式入口完整对照。v001脚本保留用于追溯旧监控问题。
- `报告/`：独立评审、154段可信度、五事件原视频复核、3D探针及完整四臂分析。
- `结果摘要/`：缓存结果、六次完整运行摘要、接口/源码/归档验收。
- `原始服务器证据.tar.gz`：六次运行的预测、状态、日志、退出码、评分、诊断及293项文件清单。
- `本地实验原始证据.zip`：本地对照、复核、源脚本、失败记录与分析的原始证据；含选定复核图和30张参考帧，不含重复大视频、通用软件依赖、逐帧PNG及较大的原始热图。
- `大资产关联.json`：外部原ZIP及未重复打包的原始热图、PNG等中间证据的实际本机路径、体积和SHA。后者用于追溯，不是候选推理依赖。
- `校验交付.py`：只读核验本文件夹及两个原始证据归档的SHA；不训练、不推理、不联网。

先运行 `python 校验交付.py`，再按下面的方式恢复。查看结论可直接读 [独立采用评审](报告/review/最终采用评审.md)、[154段可信度](报告/review/154段评估可信度.md)、[五事件画面复核](报告/visual_review/五事件视觉复核.md) 和 [上游完整采用结论](报告/upstream_probe/full_analysis/上游完整推理采用结论.md)。报告中使用原工作目录相对路径描述的详细JSON，在原始证据ZIP内按原结构保留。

## 恢复与运行

需要用户原文件 `三项任务_证据与完整基线_20261020_v002.zip`（约214MiB），SHA：

`8d1cd86dd72a4e233d9908b712f3b0557d917af387e40a4e39ac1e3dc8a655bd`

在本交付文件夹中运行：

```sh
python code/restore_runtime.py --archive "/path/to/三项任务_证据与完整基线_20261020_v002.zip" \
  --output versions/v001/participant --public-output /new/path/public_data
```

本机已经从零恢复并逐SHA核验153项运行文件和17项输入。恢复不要求GPU；完整推理仍需官方环境。本次服务器为torch 2.1.2+cu118、numpy 1.26.4、TensorRT 8.6.1、onnxruntime-gpu 1.18.1、两张4090，不要为执行本包升级固定环境。

在恢复出的 `versions/v001/participant/pingpang/` 内，以官方环境运行推荐版：

```sh
python run.py --input /path/to/public_data --output /new/path/result \
  --solution participant.ds_unified_v001.solution:ThreeClassSolution --decoder gpu
```

候选同名模块内的`AndSolution`与`BinarySolution`是固定备选，不能把三者串联。`participant.z_peak_reference_v001.solution:Solution`和`participant.ds_unified_v001.combined:Solution`是本轮不采用的上游/组合对照，保留供追溯。

直接运行副本默认`participant.solution:Solution`会使用旧z_gap，并不代表当前P3或推荐候选。上述入口是乒乓球入口，不可直接作为两任务共同SOLUTION。恢复后先做官方完整性及环境检查；实际提交由队长处理。

## 交付边界

没有自行Git提交或推送。用户可上传本交付的代码和小记录；大输入ZIP、恢复后的权重和视频不进Git。原始服务器证据的时间与SHA都已保存，不能把缓存重放毫秒数当完整FPS，也不能把公开本地分当隐藏榜成绩。

本机完整研究目录：`/Users/zhanghengtao/Documents/Codex/2026-09-28/qing/work/three_tracks_v002_20261020`。

服务器独立执行目录：`/mnt/storage/experiments/20261020_three_tracks_integration_codex_v001`。其中保存已运行源码、原始结果和简短完成记录；本机最终详细报告未声称自动同步到服务器。
