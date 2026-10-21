# 最新研发候选：原3D流程＋三分类兜底

更新：最新研发候选已推进至[固定位置反复伪球v001](../20261021_static_revisit/README.md)，本目录保留三分类父版作为对照／回退及外部资产来源。以下为三分类交付时的记录。

2026-10-21接收并采用队友已完成六次GPU对照的推荐方案。父版P1＋P3为`6ba55c3`；本轮只封装、核验和发布，不训练、不重新推理、不改阈值。

## 取得完整代码与权重

- Git分支：`threeclass-candidate-20261021`。
- 完整源码：本目录`versions/v001/participant/`。Git不存权重、离线依赖ZIP、批量输出。
- 完整含权重包与队友原始交付证据：[GitHub Release](https://github.com/semiconductor007/super-AI-/releases/tag/threeclass-candidate-20261021)。发布状态以`analysis/github_release.json`成功回执为准。
- 解压`threeclass_candidate_20261021.zip`后先运行`python verify_candidate.py`；它逐项核验153个运行文件。代码和所有运行资产都在包内，不需要此前214MiB交接包。
- Git克隆用户也可用`received/code/restore_runtime.py`配合此前交接ZIP恢复，见`received/README.md`。来源及模型SHA见`received/runtime_manifest.json`。

## 必须显式选择入口

在独立副本`participant/pingpang/`下、官方环境中运行：

```sh
python integrity.py --verify
python scripts/check_env.py
python run.py --input /path/to/input --output /new/path/output --solution participant.ds_unified_v001.solution:ThreeClassSolution --decoder gpu
```

**直接运行默认solution仍是旧z_gap，不是本候选。** 不把乒乓球专用入口作为`run_all.sh`两任务共同SOLUTION。篮球仍为原参考实现；队长镜像、两任务提交入口和平台测评需单独验收。本包是方式一研发工程包，不是可直接上传的Docker镜像。

## 采用内容与结果

保持原二维、三维、融合、几何规则、旧接触小模型一换一。末尾新增固定三分类过滤：中心z信息未知且P(击球)>P(触台)时删除已有事件；即使背景概率最高也可能删除。保留事件的帧号、坐标不变，不训练3D或球检测器。

队友完整反序对照：基线80TP/25FP/12FN、51.0FPS、公开本地86.490217；本候选78TP/16FP/14FN、50.6FPS、87.866748。少9误报且多漏2触台；开发已标覆盖132/169→130/169，确认92/125→91/125。少16个已标击球独占区间输出，另28个被删未知输出不算收益。完整结果、初轮监控问题和失败方案见`received/实验记录.md`。

公开15段参与开发、确认组已打开；154段仅支持已标事件覆盖与击球混淆分析，不支持全片F1/XY精度/隐藏泛化承诺。50.6FPS的满分余量较小。

三分类方案已采用为当前研发候选；二分类、AND、桌角次峰修复及二者组合仅保留作对照。后者未合入推荐入口；不得因为文件存在就依次串联。

## 接下来的工作

**数据约定已更新：原开发33＋确认33共66段禁止继续参与开发，原development也不可调参。先读[评估冻结约定与ID](../20261021_evaluation_freeze/实验记录.md)。最终全量重训须用户明确解禁；镜像上传及正式测评暂缓。**

1. 发布交接已完成后，正式提交时在队长实际镜像核对最终两任务入口、完整性、固定环境、非严格25FPS兼容、输出与速度；本轮未触碰队长服务器。
2. 3D修复不继续沿用已失败的抢先参考选择。若另开实验，先验证“旧可用参考优先、备选须有后续配准支持”，这是待审方向，尚无收益结论。
3. 不需要为了这次接收再训练154段或重复寻找外部集；不把同一公开集上的重跑称盲测。
