# P1＋P3完整研发候选

完整代码目录：`versions/v001/participant/`。

乒乓球显式入口：`participant.contact_position_v001.solution:Solution`。

默认`participant.solution:Solution`仍为之前的z_gap，不能据默认入口判断已经启用P1和head。篮球保持该完整副本已有的官方参考实现；不要将上述仅乒乓球入口直接作为两任务共同SOLUTION。

父源码：`p1-runtime-intake-20261018`，`f5f21c1b076324bad0403e8dc88ae2099d371142`。本候选增加P3，仅改变最外层events JSON空白，不修改算法。分支：`p3-compact-runtime-20261018`，具体提交以Git记录为准。

克隆后按`EXTERNAL_ASSETS.json`的target恢复七项外置模型/离线依赖并逐SHA核验；Git不包含这些资产、原视频、TensorRT引擎或批量输出。本机完整副本已有七资产。源码逐文件哈希见`analysis/runtime_manifest.json`。

本地核验见`analysis/verification.json`：实际finish方法使用冻结上游及head结果，15段/110落点，返回值、内存诊断和固定时钟下performance一致；events只减少空白，约减43.16%。该运行不加载模型，不能充当官方完整推理自测。

父P1同批公开本地总分86.490217、约51.1FPS；这些是父版历史结果，P3没有重新测完整FPS/成绩。正式提交前应对最终固定包另做官方流程验收。现有服务器默认与平台镜像不随本地候选自动更新。

构建与验收脚本仅可对不存在的versions/v001目录首次执行，已有版本拒绝覆盖：

```powershell
python experiments/20261018_p3_compact_diagnostics/code/implement_and_verify.py
```

它依赖本地已有父完整副本和原始交付证据包；详细路径、验证范围和结论见`实验记录.md`。
