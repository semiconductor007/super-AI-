# 文件与原始资料索引

本包在原目录旁新建，原 15 组实验、压缩包、原图和视频均保留。它是 GitHub 阅读与接手包；完整原始证据仍由原资料持有人保存。

## 15 组报告映射

|包内报告|原目录与文件|
|---|---|
|[00_e04.md](../reports/00_e04.md)|`官方原版加E04实验_20261012/实验记录.md`|
|[01_local.md](../reports/01_local.md)|`乒乓球本机改进实验_20261013/实验记录.md`|
|[02_strategy.md](../reports/02_strategy.md)|`乒乓球新策略实验_20261013/完整实验记录.md`|
|[03_y_diameter.md](../reports/03_y_diameter.md)|`乒乓球_y精度与球径验证_20261013/完整实验记录.md`|
|[04_z_height.md](../reports/04_z_height.md)|`乒乓球_z高度验证_20261013/完整实验记录.md`|
|[05_relative_height.md](../reports/05_relative_height.md)|`乒乓球_相对高度验证_20261013/完整实验记录.md`|
|[06_case.md](../reports/06_case.md)|`乒乓球_第一个案例_相对高度标注_20261013/case_audit.md`|
|[07_z_failure.md](../reports/07_z_failure.md)|`乒乓球_z失败诊断与改进_20261014/本轮诊断与改进记录.md`|
|[08_backend.md](../reports/08_backend.md)|`乒乓球_三维后端对照实验_20261014/实验记录.md`|
|[08b_backend_scoring.md](../reports/08b_backend_scoring.md)|`乒乓球_三维后端试跑评分_20261014/评分结果与实验记录.md`|
|[09_valley.md](../reports/09_valley.md)|`乒乓球_z谷底漏报诊断与改进_20261014/实验记录.md`|
|[10_short_window.md](../reports/10_short_window.md)|`乒乓球_z短窗口研究_20261014/实验记录.md`|
|[11_endpoint.md](../reports/11_endpoint.md)|`乒乓球_拖影端点落点实验_20261014/实验记录.md`|
|[12_errors.md](../reports/12_errors.md)|`乒乓球_全部漏报误报归因_20261014/原因汇总与逐例清单.md`|
|[13_height.md](../reports/13_height.md)|`乒乓球_相对谷深高度门实验_20261014/实验记录.md`|

报告正文保留原轮次的结论和时间背景。整理时增加来源提示，并将未收录附件的 Markdown 链接改为路径文字；旧文中“本轮”“当前”等措辞不能覆盖[团队交接](TEAM_HANDOFF.md)里的最终采用状态。

## 核心代码的来源

`source/` 是关键算法快照；文件内容按原样复制或从 ZIP 按原字节提取。绝对路径、导入布局和缺少的数据依赖尚未统一迁移。完整对应关系见 [PACKAGE_MANIFEST.json](../PACKAGE_MANIFEST.json)。

|源码类别|来源|
|---|---|
|`height`、`context`、`valley`、`endpoint`|对应最近四轮生成脚本|
|`pilot`、`backend`|三维后端对照和公开集试跑|
|`official/bounce_events.py`、`legacy/e04_segmented.py`|官方原版加 E04 的内部代码压缩包|
|`legacy/event_variants.py`|新策略实验内部代码压缩包|
|`legacy/decode_y.py`|y 精度实验内部代码压缩包|
|`legacy/z_core.py`、`legacy/relative_core.py`|绝对 z 和相对高度实验内部代码压缩包|

上游源码片段及其许可证保存在 `source/backend/upstream_source_excerpt/`。本次未给原作者代码重新指定许可证。

## 没有重复放入精简包的材料

|材料|保留位置与用途|
|---|---|
|全量原图、逐帧拼图、视频预览|原实验 `visual/`、`fn_visual/`、`fp/`、`关键帧/`；逐例视觉复查时按文件索引取回|
|模型推理窗口、配准记录和大量中间数组|原实验 `runs/`、`motion_inputs/`、`analysis/`；完整重跑和深层归因时取回|
|完整日志、绘图导出脚本、更多审阅记录|对应原目录或内部 ZIP；精简包保留决定、主要算法和复算所需证据|
|重复打包文件|原目录全部保留；8 个顶层 ZIP 的 Python 与展开目录有同哈希副本|
|含独有历史源码的 6 个内部 ZIP|E04、新策略、y 与球径、绝对 z、相对 z、首个案例；本包提取了关键算法，其他脚本仍在原 ZIP|

`SOURCE_INVENTORY.json` 逐项记录原目录 1383 个文件的相对路径、大小和 SHA256。压缩包记录的是整个归档的哈希，包内已提取代码另在 `PACKAGE_MANIFEST.json` 用 `归档路径!/成员路径` 标注。原始资料需从原作者处取得；清单本身不含未收录文件内容。

## 复算结果与源文件的关系

[高度门预期](../reproduce/height/expected.json)保留原四臂预期；[统一对照预期](../reproduce/references.json)从原谷底、短窗口、端点评分报告整合，保留每视频匹配和端点配对细节。预测按 SHA256 去重，不改变帧号、坐标或顺序。

[高度门候选](../records/height_candidates.json)合并原 15 个 `runs/videos/*.json` 对象，每项带原文件路径与哈希，未改变候选内容。它与[抑制审计](../records/height_suppression_audit.json)可用于接续时间间隔和高度门研究。

新编的说明、统一比较入口、候选重放入口和文件校验工具均在清单中标为整理时新增或改编。已执行验证见[验证记录](../VERIFICATION.json)。
