# 复算与代码接手

本包提供跨机器的离线复算入口。进入解压后的 `github_handoff` 文件夹，用 Python 3.9 或更新版本运行；Windows 可将 `python3` 换成 `py -3`。三个入口只依赖 Python 标准库，输入路径相对于脚本自身，可离开原目录运行。

## 先验证交接文件

```sh
python3 tools/verify_package.py
```

该命令检查文件校验值、包内文档链接及网页上传所需的文件大小和数量。首次交接应通过；后续开发修改文件后，旧校验值不同是正常的，应保留原清单用于追溯。

## 复算最新高度门四臂

```sh
python3 reproduce/height/recompute.py
```

预期打印 `PASS`。原冻结评分器、GT、manifest 和四组预测按原样保留，逐字段核对每视频匹配及汇总结果，浮点误差容差为 1e-12。

|实验臂|准确性分 /75|TP|FP|FN|
|---|---:|---:|---:|---:|
|baseline|55.04694271|59|7|33|
|soft_025|53.77609108|58|9|34|
|soft_050 主臂|54.24497429|59|9|33|
|soft_100|54.43889141|60|10|32|

高度门的 baseline 使用原球点坐标；当前端点精修主方案与它事件时刻、数量、成绩相同，但部分坐标不同。

## 复算谷底与短窗口及端点对照

```sh
python3 reproduce/compare_saved.py
```

此入口统一核对 z 谷底四臂、短窗口三臂、端点六臂，共 13 个结果组。重复的预测流按哈希复用。冻结评分器、标注、视频元数据与高度门一致；预期结果来自原实验保存报告，包括逐事件匹配、分视角与全局结果。端点部分另核对固定时间配对的坐标误差，59 对主分析与 64 对辅助分析是嵌套样本。

这些结果组与高度门合计 17 组对照，但并非 17 个独立数据集，也不代表重新运行了神经网络。

## 复算高度门与相邻事件抑制

```sh
python3 reproduce/replay_height_candidates.py
```

预期为 15 段视频、115 个已保存中心谷底、四臂共 460 项决定全部一致。该入口读取[保存候选](../records/height_candidates.json)，调用原 `select` 函数，核对每条拒绝理由、相邻前驱以及最终四组预测；不会生成新实验臂。

这能复核“放宽高度门怎样通过 10 帧间隔压制掉旧真阳性”。它不重新从旧 z 数组计算谷底，也不验证 z 是否等于真实高度。

## 关键代码入口

|要处理的环节|代码快照|协议与输入|
|---|---|---|
|高度门与时间间隔抑制|[run_height.py](../source/height/run_height.py)|[高度门协议](../records/height_protocol.json)、[候选数据](../records/height_candidates.json)|
|5 点窗口及保留旧事件的补充策略|[run_context.py](../source/context/run_context.py)|[短窗口协议](../records/context_protocol.json)|
|相机补偿和 z 谷底触台规则|[experiment.py](../source/valley/experiment.py)、[motion_compensation_v2.py](../source/valley/motion_compensation_v2.py)|[四臂协议](../records/valley_protocol.json)、[配准协议](../records/motion_protocol_v2.json)|
|原图拖影端点和轨迹衔接|[endpoint.py](../source/endpoint/endpoint.py)|[端点协议](../records/endpoint_protocol.json)|
|三维模型适配与坐标换算|[backend.py](../source/backend/backend.py)|[权重来源与哈希](../records/backend_weight_receipt.json)|
|早期公开集试跑与人工桌点接入|[run_public_pilot.py](../source/pilot/run_public_pilot.py)|[公开集协议](../records/public_pilot_protocol.json)、[桌点](../records/public_table_inputs.json)|
|旧物理拟合与 y 解码思路|`source/legacy/`|从原压缩包提取的代码，状态见历史实验报告|

## 完整重跑前补齐输入

目前目录是多个实验导出包，不是完整应用仓库。`source/` 快照未改写原 `work/...` 路径和协议里的历史绝对路径；部分导出代码也不是完整依赖闭包。迁移时先以配置参数统一输入、输出与模型路径，再核对协议哈希，避免覆盖冻结基线。

|需要的材料|当前状态|接手方式|
|---|---|---|
|15 段完整原视频及真实帧时间|本包未收录；原目录只有少量可视化视频|按 `reproduce/height/manifest.json` 的视频身份找原数据持有人补齐，不能用标注视频替代原始输入|
|官方球检测模型及逐帧球轨迹、推理回执|本包未收录完整集|按 `records/public_pilot_protocol.json` 的 `sources` 和哈希找回，保持官方检测输入一致|
|三维模型 checkpoint|本包无权重；保留下载来源、成员名、SHA256|文件名 `official_uplifting_ours.pt`；核对 `records/backend_weight_receipt.json`，SHA256 为 `fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77`|
|上游三维模型源码|收录 3 个源码片段和上游许可证|快照在 `source/backend/upstream_source_excerpt/`；原代码预期 `upstream/` 布局，尚需迁移接线|
|原窗口、四个移动视频配准缓存及回执|精简包只带当前高度门候选与协议|较完整缓存仍在原目录的 z 谷底、短窗口和后端试跑包，按 `SOURCE_INVENTORY.json` 定位|
|推理软件环境|原生成代码涉及 NumPy、PyTorch、OpenCV 等|按原工作环境恢复；本包没有宣称完整推理依赖已安装或全流程可运行|

桌点含人工/AI辅助输入，v000094 仍未支持。导出协议中的原工作区路径只是来源线索，不是本包复算依赖。没有运行端到端速度测试，因此不能把 /75 分加上一个推测的速度分。
