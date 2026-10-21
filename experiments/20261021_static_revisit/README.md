# 固定位置反复伪球原型 v001

独立研发实验，本地检查通过，完整GPU精度／FPS待验证，尚未替代当前三分类候选。结论、数据边界、命令和停止条件见[实验记录](实验记录.md)。

完整副本为 `versions/v001/participant/`；在其pingpang任务下显式选择 `participant.static_revisit_v001.solution:Solution`。默认入口仍旧版，篮球不得使用此乒乓球专用入口。

Git记录完整源码和小型证据，9项原模型／离线依赖按 `runtime_manifest.json` 恢复；来源为[父候选Release](https://github.com/semiconductor007/super-AI-/releases/tag/threeclass-candidate-20261021)，没有新增权重。已有父完整包时添加本目录3个新推理文件即可，逐项核对156文件清单。3个文件依赖的父代码都须存在，不能单独运行它们。

原88段可开发；原开发33＋确认33共66段禁止开发，准确ID和规定见[评估用途冻结](../20261021_evaluation_freeze/实验记录.md)。本轮没有用受保护视频、特征或标签作计算。当前材料不能证明隐藏集泛化。
