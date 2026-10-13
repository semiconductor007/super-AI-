# E06 v003 台面区域研究原型：未采用

完整官方小代码独立副本，默认原入口未改。研究入口为 `participant.e06_v003.solution:Solution`，仅实现乒乓球；不可用同名入口跑篮球联合测试。

该版固定图像仅1/13 usable，三帧实际模型检查中两组均未形成可信区域，停止公开评分和GPU推进。许可未核实，不能作为已获授权的提交模型。

## 外部资产

- 原工程包 `D:/mCloudDownload/participant.zip`，SHA256 `93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052`。
- 原球权重 `participant/pingpang/participant/weights/ball.onnx`，SHA256 `a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543`。
- 本机上一探测轮 `experiments/20261013_e06_segmentation_probe/runs/onnx_v1/table_surface.onnx`，SHA256 `88133719f685952f5a577a95b9d955b39d4fdbdc7cee184ce89329c8304ed940`。本轮Segmenter直接引用此文件，未复制/上传；若研究prepare，须自行将同哈希文件链接至本副本 `pingpang/participant/weights/e06/table_surface.onnx`。完整prepare尚未测试。
- 图像来源与概率缓存沿用探测轮；训练抽样表见上一v002目录analysis/training_selection.json，所有实际本轮输入哈希在运行JSON中。图片、视频、数组不入Git。克隆代码不等于已具有运行资产。

先用 `code/materialize_official_v2.py --archive <原包> --version <本versions/v003>` 恢复官方小文件/public_data及原球权重链接。此脚本核对原有文件，不覆盖改动。原官方README保持原样，本说明另存。

## 本地检查

隔离Python3.10，numpy1.26.4、OpenCV4.10.0、ORT1.18.1 CPU；无需升级服务器固定环境。

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PATH='C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/e06-segmentation-env310/Library/bin;'+$env:PATH
$py='C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/e06-segmentation-env310/python.exe'
& $py experiments/20261013_e06_v003_surface/code/check_surface.py --data-root D:/mCloudDownload --run-id <新运行名>
& $py experiments/20261013_e06_v003_surface/code/check_state.py --data-root D:/mCloudDownload --run-id <新运行名>
& $py experiments/20261013_e06_v003_surface/code/check_segmenter_temporal.py --data-root D:/mCloudDownload --run-id <新运行名>
& $py experiments/20261013_e06_v003_surface/code/diagnose_net_gate.py --output <新的JSON路径>
& $py experiments/20261013_e06_v003_surface/code/diagnose_quad_fit.py --output <新的JSON路径>
```

两项诊断只编译分析用AST函数，不改运行包、没有另外一个参赛版本。诊断固定原config，分别移除net必要条件、改用四条包围支持线；均出现合成半桌误通过，不采纳。不可把这些分析函数指定为正式运行入口。

检查脚本保留新运行目录，拒绝覆盖。缓存球轨迹的生命周期验证没有跑真实球模型；6次ORT图像调用不能代替完整GPU推理或比赛FPS。
