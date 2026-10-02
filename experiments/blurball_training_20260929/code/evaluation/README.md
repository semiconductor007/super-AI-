# 训练后检查点评估：独立模块、固定规则、保留旧结果

本目录只负责评估训练后的一个确定检查点。不会覆盖默认参考 `participant/solution.py`，不会改旧的 `participant/blurball_solution.py`、BlurBall runtime、两种事件后处理、旧预训练权重或历史预测。

## 结构

- `blurball_trained_eval/solution.py`：继承已冻结的 `participant.blurball_solution.Solution`，只重写prepare。reset/process_frame/finish_video直接继承，保持帧号、球定位、事件规则、尾帧及诊断输出一致。
- `run_evaluation.py`：完整运行器。安装新的参赛者包，通过官方run.py显式指定 `participant.blurball_trained_eval.solution:Solution`；依次完整运行robust与official；独立格式校验和旧评分器计算分数。
- `checkpoint_provenance.template.json`：检查点来源模板，必须用真实训练审计信息填写。
- `TRAINING_EVALUATION_REPORT.template.md`：结果审计模板。
- `test_evaluation.py`：无GPU接口与隔离测试。

评估配置锁定：cuda:0、step1、阈值0.7、batch4、AMP FP16。只有检查点改变，两种后处理都完整运行。不得使用官方公开事件GT选epoch、调检测阈值或后处理参数。

## 检查点要求

训练代码应导出 `weights/best_trained.pth`，内容是 `model_state_dict`（CPU Tensor字典）及 `epoch` 等可选标量元数据，兼容 `torch.load(weights_only=True)`。包含优化器、随机状态或自定义对象的恢复state不是本评估输入。

训练后的主结果必须取 **epoch>=1** 的 `best_trained`。即使内部留出集分数没有超过初始化epoch0，也要测真实训练权重；`best_overall`允许保留epoch0，但不能用它冒充训练后模型。本适配器检查训练审计epoch与权重内部epoch一致。

对应的provenance至少包含：

```json
{
  "checkpoint_sha256": "该推理权重的真实SHA256",
  "public_validation_gt_used_for_training": false,
  "public_validation_gt_used_for_selection": false,
  "checkpoint_selection": {
    "selected_epoch": 1,
    "rule": "真实预先声明的内部留出集选择规则"
  }
}
```

这些布尔值是需要训练审计支持的声明，不是工具自动证明不存在泄漏。建议使用训练器为best_trained生成的专属sidecar，并保存数据zip、拆分manifest、配置、审计日志的SHA以及真实路径。多检查点共用审计时须明确这里的hash和epoch对应best_trained。

## 准备与执行

将本目录保存于服务器训练实验的代码目录，例如 `/mnt/storage/experiments/blurball_training_20260929/code/evaluation`。不要把输出目录放在代码目录内部。

先检查计划：不启动GPU推理，不安装参赛者模块，不创建输出目录。

```bash
python run_evaluation.py \
  --framework-root /participant/pingpang \
  --data-root /participant/pingpang/public_data \
  --checkpoint /实际训练输出/weights/best_trained.pth \
  --provenance /实际训练输出/weights/best_trained.provenance.json \
  --scorer /mnt/storage/experiments/blurball_20260929/code/scoring/score.py \
  --output-root /mnt/storage/experiments/blurball_training_20260929/evaluation/唯一运行名称 \
  --python /opt/conda/envs/conda_env/bin/python
```

主代理安排实跑后，在同一命令追加 `--execute`。本轮准备工作没有自行执行GPU训练或评估。

开始执行时，runner创建全新的输出根目录（若已存在直接拒绝），将选定权重复制为SHA命名快照，并将审计复制至同目录。两种模式均从这个快照加载，避免训练进程后续更新best文件导致两个模式测试不同模型。权重快照比对hash失败时立即停止。

模块只安装到 `participant/blurball_trained_eval/`。如果同名模块已有不同源码，拒绝覆盖，应显式升级新模块名或由主代理处理。复制代码属于官方允许改动的participant区域；官方core/入口和默认solution均不改。

## 自动验收与保存内容

- 执行前后 `integrity.py --verify`；记录受保护文件、默认solution、旧BlurBall类、runtime、旧事件代码、旧配置与预训练权重hash，确认不变。
- 记录Python/关键依赖/torch CUDA/cuDNN/GPU驱动与设备型号。只采集需要的字段，不导出环境变量、token或密码。
- 每次调用官方run.py，显式模块路径，GPU解码、7200秒限制；不打开CPU fallback。
- 每个模式记录命令、完整进程日志、run_status、独立validation输出、GPU约0.5秒采样、逐视频PyTorch峰值、逐帧轨迹、事件与评分。验证非零退出会中止，不能忽略后继续报通过。
- 由旧独立评分器对官方公开GT计分。拒绝将不完整或超时运行视为有总分的成功实验。
- `evaluation_summary.json`记录两个完整运行及最终完整性结果；故障时保留已产生记录，状态写failed，不覆盖旧试验。
- 不在程序中自动挑选robust/official中的较高分作为最终方案；主模式仍是预先声明的robust。

程序只打印计划时不做GPU可用性探测。真正执行时环境检查会导入torch并枚举设备，但不会训练；随后才启动两个完整推理。

## 验证范围

4项无GPU测试已通过：provenance hash/epoch0/公开GT声明检查、拒绝覆盖模块与旧输出、plan只读、三生命周期方法直接继承及固定配置。真实权重、GPU兼容性和分数必须等实际运行；这些合成测试不能作为训练效果证据。

最终报告用语：**“公开验证集本地复现分，非官方隐藏榜单分”**。训练内部留出集的定位指标与比赛触台F1是两个不同指标，须分别报告。
