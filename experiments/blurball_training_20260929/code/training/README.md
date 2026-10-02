# BlurBall 最小训练模块

只使用用户提供的 `pp_train_data.zip` 中的训练视频及其球框，不读取官方公开验证集 GT，不把训练集生成的代理落点当作真实触台标签。

## 已确认的数据和监督

- 154 个视频、25 个目录组、23,690 帧；20,846 帧有单个球框，2,844 帧没有球框。
- JSON 的坐标尺寸有 1280×720、1266×720、1920×1080，程序同时读取视频实际分辨率。先把 JSON 球框中心缩放到实际视频坐标，再施加与推理一致的中心仿射变换。
- 单球框中心是监督；没有球标注、多个球框、非有限/无效框、超出模型裁剪范围的中心、尾部合成填充帧，全部通过 mask 排除。无球标注不被解释为球不存在。
- 不删除真实重复帧，不跨视频拼接，不创建角度、模糊长度或触台事件标签。
- 使用 RGB，512×288，ImageNet mean/std；三输入三输出，每个输出对应同位置输入帧。
- 每个球中心生成连续二维 Gaussian 热图，sigma=2.5 个模型像素。使用仅在有标注帧上计算的 sigmoid-MSE。官方 `train_blur.yaml` 本身采用 sigmoid-MSE；这里改变监督形状以适配只有中心、没有模糊标注的数据。

## 固定实验设计

- 在任何拟合前固定验证组为 `03,08,11,15,23`，其余 20 组训练。按来源视频父目录隔离，同一目录的视频不会分到两侧。目录分组不等于已经证实所有跨组画面来自完全独立比赛；记录这一限制。
- 默认最多 8 epoch，Adam，LR=2e-5，batch=8，AMP，梯度裁剪=1，BN running mean/variance 冻结，seed=20260929，连续 3 次未提高训练后最佳指标则停止。
- 每个完整视频按 stride=3 取不重叠三帧窗口。尾窗只复制输入，复制部分 mask=False。全部窗口无有效监督时跳过。视频 FPS 可以不同；始终保持原始连续帧及标签，不按 25fps 重采样。
- 先评估未经微调的原始官方权重，保存 epoch=0 基线。
- 固定内部检测阈值 0.7。优先以内部验证集 `hit_rate_10px_at1080p` 最大选择权重；完全相同时选择较小 masked sigmoid-MSE。另记录 20/50px 命中率、检测覆盖率、已检出帧平均/中位误差。误差统一到 1920×1080 坐标尺度。
- 这些只是**有球标注训练留出帧的球心定位指标**，不是官方触台事件 F1 或比赛总分，也不计算缺标注帧上的假阳性。
- `best_trained.pth` 总是 epoch>=1，用来完成实际微调后的比赛流程评估。
- `best_overall.pth` 可以是 epoch=0；如果训练后内部指标变差，记录事实并可保留原模型作为默认，不把原权重的结果冒充训练后结果。

## 部署与 CPU 缓存准备

把整个 `training/` 目录放到服务器实验 `code/` 内，与 `blurball_runtime/` 同级；runtime 复用已验收的 BlurBall 推理包，不安装升级基础依赖。

```sh
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage/experiments/blurball_training_20260929/code
export PYTHONPATH=/mnt/storage/experiments/blurball_training_20260929/code:/mnt/storage/experiments/blurball_20260929/code
python -m unittest training.test_supervision -v
python -m training.prepare \
  --dataset-root /mnt/storage/datasets/pp_train_data \
  --cache-dir /mnt/storage/experiments/blurball_training_20260929/cache \
  --num-shards 4 --shard-index 0
```

可同时运行四个进程，分别 `--shard-index 0/1/2/3`，每个进程只写自己分到的视频。也支持 `--start`/`--limit` 分批；再次运行会复用指纹一致且完整的缓存。每个视频保存：

- `rgb.npy`：预处理后的 RGB uint8，模型输入尺寸，mmap 按需读取；全量约 10.48 GB 十进制。
- `labels.npz`：真实/模型球中心、known mask、逆仿射。
- `metadata.json`：原视频及标注坐标尺寸、缩放率、帧数、异常计数、输入指纹。

全部输出先写临时文件再原子替换。训练默认要求恰有 154 份完成缓存，避免缓存仅完成部分便误开训。缓存只在持久目录；断开终端不会删除它。

## 完整训练命令

```sh
python -m training.train \
  --cache-dir /mnt/storage/experiments/blurball_training_20260929/cache \
  --weights /mnt/storage/experiments/blurball_20260929/artifacts/blurball_best \
  --run-dir /mnt/storage/experiments/blurball_training_20260929/train_run \
  --runtime-package blurball_runtime \
  --validation-groups 03,08,11,15,23 \
  --epochs 8 --batch-size 8 --learning-rate 0.00002 --seed 20260929 \
  --validation-threshold 0.7 --workers 4 --device cuda:0
```

先做只评估原模型的独立检查，可使用新目录加 `--evaluate-only`。一个训练批次的开发检查可使用新目录加 `--max-train-batches 1 --epochs 1`；此模式会在审计中标明 `partial_epoch_smoke_run=true`，不能当作完整训练实验。

## 断点恢复和产物

```sh
python -m training.train <与原训练相同参数> \
  --resume /path/to/train_run/checkpoints/epoch_003.state.pt
```

每个 epoch 保存可恢复训练状态以及轻量推理权重；split、学习率、阈值、sigma、随机种子、批大小等关键配置变化会拒绝续训。恢复文件包含优化器和随机状态，只应加载自己生成的可信训练状态。恢复时会从 state 指定的不可变 epoch 导出重建两个 best 权重，并检查 epoch/验证标量；epoch=0 从 pretrained_evaluated.pth 恢复。日志、audit 和 provenance 随恢复立即重建，即使已经到达最后 epoch、不再训练，也不会沿用中断时过期的选权重记录。

- `config.json`、`split.json`、`cache_manifest.json`：固定实验配置、组/视频划分、数据来源。
- `epochs.jsonl`、`epochs.csv`：epoch=0 基线及每次训练记录。
- `checkpoints/epoch_XXX.state.pt`、`latest_state.json`：原子训练快照及最后一次完成 epoch。
- `weights/epoch_XXX.pth`、`best_trained.pth`、`best_overall.pth`、`pretrained_evaluated.pth`：推理权重；仅 Tensor state_dict 和标量，可直接用旧 runtime 的 `torch.load(weights_only=True)` 严格读取。
- `training_audit.json`：历次指标、选权重规则、选中 epoch、权重 SHA-256、训练墙钟、GPU 峰值 allocated/reserved 显存，以及两个 `public_validation_gt_used_for_* = false` 声明。
- `weights/best_trained.provenance.json`：评估包需要的轻量来源证据，包含顶层 SHA-256、选中 epoch>=1、规则、两个数据隔离声明和完整 audit 路径。

不在该模块计算正式比赛分数；训练完成后由独立评估流程载入 `best_trained.pth`，保持预定事件算法、阈值、公开验证集和评分快照不变，计算真实触台事件指标。
