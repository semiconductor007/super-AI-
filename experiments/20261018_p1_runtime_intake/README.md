# P1位置专用推理：独立接收候选

Git分支：`p1-runtime-intake-20261018`；父候选提交：`ef148397bb4aa445f49b1ff1269a0bf7a0c3529a`。

完整工程源码在`versions/v001/participant/`。**乒乓球显式入口为`participant.contact_position_v001.solution:Solution`**。默认`participant.solution:Solution`仍是原z_gap父版；本次没有部署到任何服务器或修改正在上传的平台工程。

P1只跳过z模型位置计算之后、下游未使用的旋转分支。原141文件保持，新增3文件，全部144文件身份见`analysis/runtime_manifest.json`。P2线程方案未接收。本地完整副本已包含资产；从Git克隆后，七项权重/离线依赖按`EXTERNAL_ASSETS.json`的来源、大小及SHA恢复，不通过升级环境补依赖。小head也不在Git中。

## 结果与验收状态

接收的是队友已完成的真实运行证据，本轮没有重新训练/推理。P1同批ABBA：对照50.3/50.1 FPS，优化51.4/50.8 FPS；平均推理42.05→41.25秒，约减少1.9%。两臂均80TP/25FP/12FN，公开本地复算86.490217分，速度均满分，不能与历史49.6 FPS跨批拼接宣称涨分。

固定上游真实输入的1050窗口/70批CUDA位置及完整下游回放严格一致；8次有效完整运行最终预测字节一致。**完整跨进程中间浮点值严格比较未通过，原版重复运行也有差异，原因未定位；P1保持实验候选，不标记为整体严格等价已验收替代。** 没有隐藏集正确率或固定FPS承诺。

## 复现

先阅读根`AGENTS.md`、本实验`实验记录.md`，检查既有任务、GPU与两题官方完整性/环境。GPU任务仍须有具体范围，当前不盲跑历史执行器、不覆盖旧输出。

在新独立副本补齐资产后，进入`versions/v001/participant/pingpang`：

```bash
python run.py --input /mnt/storage/participant/pingpang/public_data \
  --output <全新输出目录> --decoder gpu \
  --solution participant.contact_position_v001.solution:Solution
```

对照入口：`participant.contact_pair_v001.solution:Solution`。该P1入口只有乒乓球实现，不能直接作为两题`run_all.sh`共同SOLUTION。正式整合/上传还需单独处理入口及两题验收。

本地只读核验：`python code/verify_received.py`。原交付包和完整原始证据仍在本机`20261018_乒乓球完整交付包/`，归档路径/SHA见`analysis/intake_receipt.json`；小型结果及严格失败摘要见`analysis/received_runs.json`。原档不因接收而改写。

后续动作仅在明确授权后进行：先用相同上游输入验证P1，保留原版自重复作为数值波动对照；判定规则在观察新结果前冻结。未知权重/源码/模型配置或训练状态应回原forward。无需为了接收重复跑八轮、不扫阈值或扩充标注。
