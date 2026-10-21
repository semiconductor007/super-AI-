# 历史85.17版V002同66段评估

先读[实验记录](实验记录.md)。这是用户指定的冻结版本对照；不得据此评估材料开发、训练、调参或选择候选。66段的用途限制见[冻结规则](../20261021_evaluation_freeze/实验记录.md)。

## 恢复运行环境

1. 原提交包：`../20261016_gap_v002_delivery/delivery/gap_v002_85.17_20261016.zip`，SHA256 `59a54aafbb2d8d945384a3c9eac7f08a1052b5dd8eae6e10353c278b9bd16c9b`。五模型及离线依赖均来自该包；逐文件路径、大小和SHA见`protocol.json`、`source_package/PACKAGE_MANIFEST.json`。
2. `versions/submitted/participant/`保存原包小源码；Git不包含模型、二进制依赖、训练视频、标签和批量输出。缺失文件按原包清单恢复，不能替换为当前同名模块。
3. 输入、标签、采样元数据及评分依赖沿用`../20261021_frozen66_evaluation/`和`../20261016_event_verifier/`中原记录路径及哈希，不能换组或重新生成标签。源标签为根目录`04_训练集事件标注_154段.json`，SHA见评分代码。实际66源视频从服务器`datasets/pp_train_data.zip`读取并逐源SHA校验。
4. `code/prepare.py`用于全新独立恢复目录，现有协议或运行不得覆盖。`code/run_server.py`使用研究服务器固定环境、历史原包默认入口和前两次同一TRT缓存。其规范片段驱动不是官方速度测试。

## 命令与证据

本机准备（仅对未恢复的新目录）：

```text
python -B -X utf8 experiments/20261021_v00266_comparison/code/prepare.py
```

研究服务器已按冻结协议恢复资产并通过SHA后：

```bash
source /mnt/storage/competition_setup/env.sh
cd /mnt/storage
PYTHONDONTWRITEBYTECODE=1 python -B -u experiments/20261021_v00266_comparison/code/run_server.py
```

预测取回并核对`seal.json`后，本机同规则评分：

```text
python -B -X utf8 experiments/20261021_v00266_comparison/code/score_existing_labels.py
```

执行前须建立`analysis/`；评分协议已有时会拒绝覆盖，应在新的评估副本复算。原始预测、93片段索引、身份、两任务预检、状态、退出码和日志保存在`runs/evaluation_v001/`及`received/`，大输出不纳Git。汇总比较写入`analysis/comparison.json`。本次不产生新的官方公开15段成绩、官方FPS或隐藏分。
