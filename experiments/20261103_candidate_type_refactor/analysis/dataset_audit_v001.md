# 候选类型数据封包与训练入口只读审计

2026-11-03，本地 D:\mCloudDownload，执行者 `/root/coverage19_a`。数据在训练前已封存；本子任务未训练模型、拟合标准化、执行评分或读取后续训练结果。

## 已封存数据

`runs/dataset_v001/dataset.npz` 保留全部921个固定候选，`X`为float64的921×45矩阵。特征数值及上下文判据完全调用C实现的共享`features.extract_candidate`，封包脚本未另造特征。

| 最终训练标签 | 数量 |
|---|---:|
| table_contact / 0 | 462 |
| racket_hit / 1 | 168 |
| background / 2（来源暂定背景） | 110 |
| excluded / -1 | 181 |

原758个合格中心中，18个因固定上下文不足被排除：触台10、拍击1、暂定背景7。全部921行有876行上下文充分，45行不足（缺左19、缺右26）。原unknown、重叠和边界保留标签不变，未将其改成背景。标签依据仍是原来源完成声明的暂定开发材料，不是专家无漏保证。

10个camera_family的留一训练侧均有三类；最小训练支持为触台351、拍击108、背景73。各组实际支持与上下文剔除见`analysis/dataset_v001_summary.json`。其中`lofo_support.train_labels`同时列出该侧excluded数量用于审计；excluded不属于实际fit输入。

数组键固定为：`X`、`y`、`eligible`、`context_sufficient`、`camera_family`、`video_id`、`native_frame`、`native_pts`、`p1_member`、`release_member`、`feature_names`。行按video_id、native_frame排序。NPZ用`allow_pickle=False`回读后，全部数组形状、dtype及值与内存一致。

## 身份及来源检查

- 18项输入SHA全部通过，开发/native/candidate视频集合严格等于允许121；保护33仅读取ID排除表，没有读取其内容或混合154标签。
- raw输入记录f的球坐标属于原生f−1；每片f=0 padding共121条丢弃，另1条无video_id热身记录忽略。候选native帧已完成修正，不再减1。
- 921候选逐一核验原生PTS、raw[candidate_input_frame]球心、原资格记录球心和图像尺寸一致。
- 原P1 799条及release 855条输出坐标逐一与正确raw中心相同。原799完整值在release中保留，成员集合只作元数据，未传入特征函数。
- 9槽顺序、exact center、无重复观测、缺槽全零、45维有限值，以及共享常量与冻结方法协议一致性均通过。
- 源码、方法协议、数据协议与实际features源码副本保存在`runs/dataset_v001/source/`，完整哈希链在`receipt.json`。

主要SHA256：

| 产物 | SHA256 |
|---|---|
| dataset.npz | `19c209b047bdbeb1561d94fe82ba82c6ce4f59fa3101a44fbf6c9691e7eb109f` |
| dataset receipt | `40680a4913d45faef65bc530ca3c4809b7735ada474a9d98618452ffa2d75c8b` |
| dataset protocol | `cca192da87e160b464d98f15307612e98d15bd5cbd009c29aa850c0e9daf79a4` |
| method protocol | `9f5f68c464c71c42a9e17989467372bc9e6c800775601b335ec759d8eb2667b7` |
| build_dataset.py | `a35fa0536668bae59769123208f843b1a122a423c10a9988eacac5f51b67f98c` |
| shared features.py | `c0d4302987c9e4ec9a6e5469f24f12098e89812078fe1372c16a3be0c4b1b86b` |

## 训练入口只读审计

已审阅`code/train_compare.py`，SHA256为`c61284ad9582e26f8782b83a7b19617d107d67b561d7de052f0d0e8ad87c3bb7`。详细字段记录见`analysis/dataset_runner_review_v001.json`，未发现数据接口或分组隔离阻断项：

- prepare核验数据收据的输出与所有来源SHA，将P1/release原预测、strict基线和timeline绑定原封存结果；正式fit前要求基线复算全对象一致。
- 每折训练只用`eligible & 非留出family`；fit只接收对应X、y，不接收来源组、成员身份或验证侧数据。
- 每折推断使用`留出family & context_sufficient`，不以GT中心资格决定是否推断。全部同来源片段位于同一折，unknown/边界中心可以在有观测上下文时得到预测，之后由原评分协议处理。
- context不足的原输出保留。父/补报membership仅核对输出映射，不进入模型输入。
- 最终全开发拟合路径与组外结果区分，且受预先固定的继续条件控制。本审计未执行该路径。

数值无效分支采用离线fail-stop，便于暴露训练/评分错误；根agent已明确这是有意的离线完整性行为，部署时保留原事件的fallback尚未实施。本审计未通过后续训练结果重新核验任何分数，也未修改封存runner。

## 文件边界

NPZ和`candidate_records.jsonl`仅本地保存；共享小型summary、协议、脚本与收据。原始标签、预测、候选规则、方法协议和C特征实现均未由本子任务改动。

复现封包可运行`code/build_dataset.py`，必须使用新的run-name，且所有源SHA及实际build/features代码与数据协议一致；不得覆盖已封存`dataset_v001`。
