# 固定位置反复伪球原型 v001

2026-10-21四次完整对照通过，作为最新研发候选。当前三分类78TP/13FP/14FN→本候选78TP/11FP/14FN，公开本地精度63.937365→64.456845/75，总分88.937365→89.456845；本候选53.2/58.3FPS，两次预测一致。旧三分类保留回退。结论、数据边界、命令和历史缓存差异见[实验记录§8](实验记录.md)。原型运行源码冻结39a6ee0，完整156文件清单在runtime_manifest.json。

完整副本为 `versions/v001/participant/`；在其pingpang任务下显式选择 `participant.static_revisit_v001.solution:Solution`。默认入口仍旧版，篮球不得使用此乒乓球专用入口。

Git记录完整源码和小型证据，9项原模型／离线依赖按 `runtime_manifest.json` 恢复；来源为[父候选Release](https://github.com/semiconductor007/super-AI-/releases/tag/threeclass-candidate-20261021)，没有新增权重。已有父完整包时添加本目录3个新推理文件即可，逐项核对156文件清单。3个文件依赖的父代码都须存在，不能单独运行它们。

原88段可开发；原开发33＋确认33共66段禁止开发，准确ID和规定见[评估用途冻结](../20261021_evaluation_freeze/实验记录.md)。本轮没有用受保护视频、特征或标签作计算。当前材料不能证明隐藏集泛化。
