# 三通道154段最终拟合交付包

[下载独立运行包](runs/channel154_platform_stage_v001/channel_table154_platform_stage_v001.zip)：258,401,446 字节，SHA256 `229464d66d20260aa8f0a4d7e8d924229e99fe8e6cc7695385f53efe47bdb2a4`。

本包在已通过平台测试的原121段三通道包上，仅替换经过固定实机比较的 dense、window、gap、桌面四个权重，以及桌面权重旁的 `metadata.json`。仍使用相同三通道默认入口；两个归一化文件、官方框架与公开数据、原版篮球和其他212个成员均保持原字节。原121段[回退包](../20261109_visual_external_gate/channel_platform.md)保留。

本地封包核验已通过：217个成员、ZIP CRC、5项替换资产哈希、212项未变哈希、解包一致性、两任务官方完整性和默认入口导入。[核验回执](runs/channel154_platform_stage_v001/package_check.json)保存了具体命令与结果。篮球导入复用了既有 `z-keypoints-deps` 中的 SciPy；未安装或修改任何依赖。导入检查没有调用模型准备或推理。

154段版本在自有研发服务器上的固定比较通过：外部130段时空F1约76.60%→78.53%，公开15段本地复算87.0541→87.6768；具体口径见[评分记录](runs/scores_v001/summary.json)。这些是已有曝光材料上的固定版本比较，不是比赛隐藏分数。

**当前仅完成此独立包的本地核验，尚未宣称本154包通过目标平台测试。** 篮球仍为官方原版；最终队友篮球合并、目标平台联合自测和正式提交仍待完成。本次未改队长实例，也未提交比赛。

需要复现封包时，使用新输出目录，避免覆盖既有包：

```powershell
$env:PYTHONPATH = 'C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/z-keypoints-deps'
& 'C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/e06-segmentation-env310/python.exe' -B 'D:/mCloudDownload/experiments/20261109_final154_refit/code/package_channel154.py' --output 'D:/mCloudDownload/experiments/20261109_final154_refit/runs/channel154_platform_stage_v002'
```

[封包脚本](code/package_channel154.py)固定核验原121包、通过门槛的评分与实机评估资产，只生成本地副本。
