# 阶段1：开发资产与评价能力核验

核验日期：2026-11-02（Asia/Shanghai）。初次库存核验文件身份、获准记录结构和可用性；随后另执行全121原生视频本地CPU解码，见下节。两者均无模型推理、训练、SSH或受保护标签分析。现行用途以本实验 `data/data_policy.json` 为准。

## 已核实资产

| 资产 | 当前证据 | 可用于什么 |
| --- | --- | --- |
| 原88＋原development33，共121段 | 官方训练ZIP内全部121个原视频逐成员SHA匹配原标签和prepared索引；472,527,416字节、19,778原生帧；121份官方框标注成员均存在 | 当前开发池；原视频、原生时间、弱事件标签和框标注可恢复使用 |
| 来源覆盖 | 原split的10个保守相机来源组、20个原始目录；来源组不等于已确认独立比赛 | 按组报告收益/损失；有学习组件时在121内部隔组划分 |
| 121段现有事件标签 | 1327个沿用既有资格条件的已标事件：682触台、645击球；仅1段含显式负区间；精确XY声明0 | 已标事件区间覆盖率、已标接触类别混淆；不能把其余所有预测当真实FP |
| 固定native15 | 15个本地原生视频逐SHA匹配交付；3133帧，覆盖上述8个来源组；封存timeline有71个临时触台正例 | 快速同输入对照；仅在封存可评价区间内计算时间指标，未知区继续排除 |
| 官方公开15 | 独立公开ZIP内15视频齐全；manifest和GT与本地元数据逐字节一致；104条GT含92有效、12忽略 | 已曝光开发参考的官方帧/XY本地复算；不称独立泛化验证 |

原生平均帧率元数据约为23.82134–60，且存在多种有理数帧率。初次库存只核旧prepared中PTS数量和严格递增；后续独立解码已逐值核实全部时间戳。旧prepared还含186个25Hz连续片段，该重采样产物仅为历史资产，**新输入不能据此限制成25FPS**。

121标签中95段声明做过完整观看、26段该字段缺失；全部的人工专家验证与最终训练就绪字段均为false。这些是来源方声明，不是本次独立验证。现有事件清单不能自动证明整段背景标签完整；本轮没有把121段变成可计全片F1的新答案集，也没有重新标注。

本地旧 `participant/pingpang/public_data/videos/` 没有解压视频。视频实际存在于 `官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip`，元数据正确且文件名为UTF8。运行前在独立runtime恢复即可，不能将“旧目录为空”解释为数据丢失。

## 保护边界与验证方法

`code/data_inventory.py` 先核源split SHA与现行121/33清单；对于混合154记录JSON，仅以字节记录边界和video_id建索引，再对允许121记录做JSON解析。保护33记录不解析；ZIP也仅打开已获准121视频成员。整文件SHA计算仅用于输入身份验证，不做保护内容分析。格式改变、ID重复/缺失、请求未知ID或保护ID均失败退出，不回退成全量解析。

`runs/data_gate_checks_v001/receipt.json` 的4项检查通过，包括：保护记录含故意无效JSON而允许记录仍能读取；保护或未知请求在打开文件之前拒绝；缺失记录拒绝。原始split、标签、ZIP与历史prepared均未改动。

## 下一步可用的有限补充队列

`data/asset_next_coverage_audit_v001.json` 给出19段、4624原生帧的候选覆盖核查队列：每个允许来源组最多2段，按固定字符串与video_id的SHA排序选取；`family_05`仅有1段，因此总数19。选择不依赖标签、预测或成绩，覆盖全部10个开发来源组，包括原development的两个新增来源组。

这是一份可复现的范围建议，尚未新标注或运行，也不是新测试集。先确认最小S0/P1入口可运行；随后可在全121上报告已有正例覆盖及分组变化。若需要基于误报/F1选规则，再针对固定有限队列补齐连续可评价区间，不能用“未标即负”替代这个步骤。涉及XY改动时利用公开官方XY作曝光参考，并有限补充获准开发素材中的落点证据；当前121估计XY不冒充精确GT。

## 原生121输入已经准备完成

`code/data_prepare_native121.py` 只提取获准的121个原ZIP成员到 `cache/native121/videos/<原video_id>.mp4`，原MP4逐字节保留。先核现行121/33名单、原split与原包SHA，再读取获准成员；无重编码、补帧、丢帧、缩放或重采样。系统Python3.13复用已有PyAV17.1.0完成独立CPU解码，未安装或升级库。

实际执行19:41:56–19:43:50，121段19,778帧全部通过：视频SHA、尺寸、帧数、每一帧实际PTS与既有原生索引一致，PTS最大绝对差0。输入 `manifest.json` 提供官方所需整数FPS字段（按实测容器平均帧率取最近整数），`native_index.json` 同时保留真实有理数帧率和全部实际PTS；**整数FPS不作为时间换算依据或准入限制**。模型推理、训练、SSH均为0。

可以直接使用这121个完整原MP4建立S0/P1同输入基线，无需先按旧230/186片段拆视频。理由与边界如下：

- 历史230片段是全154视频经过旧25Hz最近帧映射后产生的连续网格段；当前获准121对应186段。这种拆法围绕25Hz目标采样格和±20ms支持窗，不等于原始视频的真实时间断点。
- 例如原`16_003`和`16_004`的实际相邻帧间隔约0.041708333秒，稳定对应约23.976FPS；旧25Hz网格却把它们切成7段和4段。`16_003`的目标0.48秒最近原帧在0.5005秒，相差20.5ms，超过旧20ms窗，遂产生人为“无支持格”。这不是原视频缺帧或需要重启算法的证据。
- 本次仅为元数据诊断，以“大于该视频中位帧间隔的1.5倍＋1e-8”列出较大间隔；121段中51段各出现一处，**51处全在倒数第二帧到最后一帧，片中0处，最大200ms**。该阈值只服务审计，未用来丢帧、切片或改变算法。
- 例如`00_001`原末两帧PTS为7.64和7.84秒；旧映射对应主体段0–191以及最后单格196。新输入仍保留全部193个原生帧及两帧间的实际200ms间隔。应单列末端缺口相关诊断，不在得到基线之前改动S0/P1的状态策略。
- 固定native15的全部15份视频都与本次121中的对应原MP4 SHA、全帧数和全PTS一致。它们是原视频改名复制，**不是从原视频裁出来的连续片段**。

上述证据允许建立忠实的原生输入基线，不证明画面中没有语义场景切换，也不证明S0/P1已适应各种时间缺口。阶段2若要研究断点处理，应把它列为明确算法假设，同输入比较；不能把25Hz预处理的假断点当作真实缺口提前写入运行规则。

新输入身份：

- `cache/native121/manifest.json` SHA256 `5e9a48240e84f5bbde8ed021812a5d05130afa9e4593b1bd46f96747dc4b7ac3`。
- `cache/native121/native_index.json` SHA256 `68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81`。
- 逐视频取证及旧映射对照：`analysis/data_native121_receipt_v001.json`，原始日志与退出0：`runs/data_native121_v001/`。

原生恢复复现命令（输出目录和回执必须不存在）：

```powershell
python -B D:\mCloudDownload\experiments\20261102_research_foundation\code\data_prepare_native121.py --workspace D:\mCloudDownload --output D:\mCloudDownload\experiments\20261102_research_foundation\cache\native121_NEW --report D:\mCloudDownload\experiments\20261102_research_foundation\analysis\data_native121_receipt_NEW.json --av-root C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps
```

## 回执与复现

- 成功库存：`analysis/data_inventory_v002.json`；SHA256 `5a421bee98226db954bf74b0f0f775436fe067a7c128fd9efaa042d50fc9e2d7`。
- 成功运行：`runs/data_inventory_v002/console.log`、`run_status.json`，退出0。
- 初次库存：`runs/data_inventory_v001/`，因假定公开视频已解压而失败；没有结果文件、模型运行或保护记录解析，失败日志保留。随后改成核验官方公开ZIP后成功。
- `data_inventory.py` SHA256 `fe6be47e6327294d60703aeb624e0c1db6619477294fc5905158d99a8f540bc7`；检查脚本SHA见对应回执。

完整复现命令（输出必须使用新名称）：

```powershell
python -B D:\mCloudDownload\experiments\20261102_research_foundation\code\data_inventory.py --root D:\mCloudDownload --shared-start C:\Users\user\AppData\Local\Temp\shared-start-intake-20261028-adilekb6\shared_start_v002 --output D:\mCloudDownload\experiments\20261102_research_foundation\analysis\data_inventory_NEW.json
python -B D:\mCloudDownload\experiments\20261102_research_foundation\code\data_inventory_checks.py --output D:\mCloudDownload\experiments\20261102_research_foundation\runs\data_gate_checks_NEW
```

Git适合纳入上述三个小脚本、清单、分析说明、日志和回执；不纳入原视频、原混合标签、ZIP、旧prepared、恢复缓存或临时提取包。该库存与输入准备不包含新版S0/P1在121段上的新预测或完整速度证据。
