# E07 桌点异步 v001：提速实验候选

公开15段ABBA完成：同步59.0/56.0FPS，异步62.7/63.8FPS；四份预测逐字节相同。中位耗时减少9.13%。**内存增量未测，中间数值探针失败，不标为完整采用，不改默认。** 详情见[实验记录](实验记录.md)。

完整源码副本：`versions/v001/participant/`。在其pingpang任务下显式选择 `participant.e07_async_reference_v001.solution:Solution`；篮球不得使用此专用入口。父版为三分类，未叠静态位置规则。

156文件SHA清单为`runtime_manifest.json`；9项权重/离线依赖仍来自[三分类父版本Release](https://github.com/semiconductor007/super-AI-/releases/tag/threeclass-candidate-20261021)，逐项按原清单恢复。不要以当前同名模块替代冻结父文件。`overlay/`仅为3项新增文件，不是可独立运行的完整工程。

服务器恢复、生命周期/固定输入检查、ABBA命令与证据路径均在实验记录中。`code/analyze.py`在证据恢复后执行且拒绝覆盖既有结果；不需要GPU。两项数值/内存限制保持原状，不事后放宽判等。

不使用冻结66段，不训练模型；结果是公开开发集本地对照，不是隐藏成绩或泛化证明。本轮任务已结束，无待执行GPU计划。
