# 截止前首选版部署

使用 [visual_shortlist_platform_stage_v001.zip](runs/visual_stage_v001/visual_shortlist_platform_stage_v001.zip)。文件 258,474,428 字节，SHA256 `b8878c9fa78781ae1334bc007493fa64129f02a42ddf76137811c2c1a609237e`。如需回退，见 [MASKED_TABLE 回退包部署](fallback_platform.md)。

ZIP 解包得到完整 `participant/` 工程。乒乓球默认入口已接入实际参加 GPU 对照的 `participant.channel_visual_shortlist_v001.solution:Solution`，篮球继续使用原官方实现。223 个成员的 CRC 和 SHA256、两任务框架完整性、默认入口导入均已通过。本包复用封存 CHANNEL_TABLE 的 196 项运行文件，叠加 7 项视觉文件及原生时间特征短窗提速，并附两任务 21 项官方公开素材和评测清单。包含可重建引擎的 ONNX，平台自测可从空缓存构建引擎。细节见 [打包核验](runs/visual_stage_v001/package_check.json) 和 [GPU 对照](实验记录.md)。

1. 把 ZIP 传到咪咕仝学队长实例的系统盘，在新暂存目录核对 `sha256sum` 后解包。备份旧工程，再将包内完整的 `participant/` 部署为系统盘的 `/participant`。若已有 `/participant` 指向数据盘，先核对实际纳入大赛镜像的目录并留存原路径。使用赛事规定的两卡 4090 和指定基础镜像。
2. 运行默认入口联合自测，核对乒乓球 15 段、2,109 帧及篮球 2 段、1,500 帧均成功，预测格式无错误。首跑的引擎构建和推理耗时分别记录。

```bash
cd /participant
check_dir=$(mktemp -d /tmp/visual-shortlist-selftest.XXXXXX)
mkdir "$check_dir/input"
ln -s /participant/pingpang/public_data "$check_dir/input/pingpang"
ln -s /participant/basketball/public_data "$check_dir/input/basketball"
env -u SOLUTION -u DECODER -u PINGPANG_BACKEND -u PINGPANG_BALL_ONNX \
  ./run_all.sh "$check_dir/input" "$check_dir/output"
```

3. 联合自测成功后，在实例页上传大赛镜像。等比赛作品页出现新镜像，再选择该镜像提交并核对评测状态。这里的 ZIP 用于部署工程，比赛作品通过平台镜像提交。

本次同批公开复算中短名单版为 **88.20 分、50.0 FPS**，原三通道为 87.05 分，回退版为 86.81 分。速度靠近满分边界，目标平台实例上的联合自测与正式隐藏成绩仍待核验。
