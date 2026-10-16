# 动感地带 AI+ 团队工程

路线：方式一，咪咕仝学平台开发提交。服务器工作区为 /mnt/storage；/participant 是 /mnt/storage/participant 的软链接。

本仓库保留服务器目录结构，用Git记录代码、配置和实验文档的变化。视频、训练数据、权重、缓存和批量输出保存在服务器，通过实验文档中的路径、来源与SHA256关联。

## 接手入口

1. 先读 AGENTS.md 中的操作边界。
2. 读 STATUS.md，了解当前方案和下一步。
3. 在 experiments/ 中阅读对应实验记录，再核对代码、配置和原始运行证据。

| 目录 | 内容 |
| --- | --- |
| participant/ | 原官方框架、参考代码和新增参赛者模块；框架保持原样 |
| competition_setup/ | 现有环境和自测辅助脚本 |
| experiments/ | 队友既有实验和后续实验的源码、配置、记录、小型结果汇总 |
| STATUS.md | 当前方案、活动任务和记录索引 |
| AGENTS.md | 所有agent的共同操作规则 |

## 数据和模型

克隆仓库不等于下载完整运行环境。先从官方工程包和训练数据包取得公开视频、原始模型、训练数据；候选权重沿用服务器已有文件。数据与权重的来源、路径、SHA256见各实验的数据说明、training_provenance.json和实验记录。

原工程ZIP SHA256：93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052。
训练ZIP SHA256：c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17。

保留的公开manifest/GT用于描述数据和本地复算，视频本身未纳入Git。公开集开发评分与官方隐藏榜单成绩应区分。

## 重现当前候选

先阅读 experiments/20261002_sg_timefit/实验记录.md。当前显式入口为participant.contact_lazy_v3.solution:Solution，按需姿态查询继承内层table_contact_v2模块与三个原有权重，不需要experiments/作为运行依赖。新配置为participant/pingpang/participant/configs/contact_lazy_v3.json，冻结v2配置哈希；三个权重位于同层weights/table_contact/，来源和SHA256见上一轮20261002_contact_geometry/analysis/packaged_weights.json。本轮没有训练或更换模型。篮球同名入口转接原官方参考Solution。

## 篮球本机候选与外部模型

2026-10-16最新篮球交付候选为D1_L2，首次冻结留出IDF1 61.40%/标准MOTA88.16%、RTX4090完整62.2～63.8FPS；说明、两份外部权重SHA、原服务器路径、显式运行命令及许可见[篮球候选交付](experiments/20261016_basketball_identity_audit/篮球候选交付.md)。运行包无experiments依赖，默认入口未切换、未提交平台；下方R1/R2/D1保留为历史研究资产。

当前篮球状态与边界见[STATUS.md](STATUS.md)。默认官方入口不变，新增方案均需显式指定入口，不能把开发集成绩当隐藏成绩。

外观研究候选为`participant.bb_reid_v1.solution:Solution`，说明见[候选README](participant/basketball/participant/bb_reid_v1/README.md)和[实验记录](experiments/20261016_basketball_identity_audit/实验记录.md)。除原官方`weights/player.onnx`外，需要另行准备`participant/basketball/participant/weights/osnet_x0_25_msmt17.onnx`，SHA256为`95cf01c49b6574453dee56fc9f94df68025a7b8f077c41539b17831042907c90`；权重不进Git。作者checkpoint来源、MIT许可、导出要求和本机位置在同目录model_card.json/PROVENANCE.md。比赛推理只依赖ORT/OpenCV/NumPy，不依赖experiments或TorchReID。完整视频/训练包/裁剪缓存依旧按实验记录中的路径和哈希另行准备，服务器不会自动同步本机文件。

本队训练外观候选为[bb_reid_finetuned_v1](participant/basketball/participant/bb_reid_finetuned_v1/README.md)，入口同名包的`solution:Solution`。独立权重`weights/osnet_x0_25_basketball_v1.onnx`的SHA256为`dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02`，对应20轮中按训练侧cal选择的第18轮，来源/数据/导出见模型卡与同一实验记录。相对A的开发集IDF1仅提高约1.66个百分点，尚未定为最终方案；原官方/作者权重分别保留。

本队训练检测候选为[bb_detector_finetuned_v1](participant/basketball/participant/bb_detector_finetuned_v1/README.md)，独立权重`weights/player_basketball_D1.onnx`的SHA256为`680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645`，原train内18场拟合/6场cal、固定20轮，保留80类头。入口同名包的`solution:Solution`；与R2的固定组合另见[bb_detector_reid_v1](participant/basketball/participant/bb_detector_reid_v1/README.md)。9段dev IDF1分别54.86%/56.36%，不等于隐藏或平台成绩；GPU完整运行验证单独记录。下载模型不随Git克隆，原权重、默认入口和队友文件保留。

环境和数据就绪后，使用原官方run_all.sh及新输出目录复现，完整命令见实验记录。原官方默认participant.solution:Solution仍保留；当前候选尚未正式提交。

## Git使用

每完成一次有意义的改动并核验后，一起提交代码、对应实验记录；状态变化时更新STATUS.md，再推送到origin。提交描述要说明改动和验证结果。不要提交账号凭据或强行纳入被忽略的大文件。

本次建仓保存的是2026-10-02看到的历史工程快照，旧实验文档日期保留；新事件候选单独提交，不伪造过去的Git提交日期。

远程仓库：https://github.com/semiconductor007/super-AI-
Git文件按原始字节保存，避免检出时自动改变官方文件换行造成完整性校验失败。

服务器已安装Git。首次推送使用当前Windows主机已有GitHub登录，通过SSH临时传入认证，仅用于本仓库请求，不写入Git或项目文件。服务器未保存永久GitHub凭据；未来推送仍需要可用认证，可复用当前主机登录，或由仓库管理员配置专用部署密钥。


## 五人离线标注包

五人分包工具与复现记录见 experiments/20261003_team_annotation/实验记录.md。源代码、小型分工清单、视频和交付ZIP的SHA纳入Git；媒体和压缩包不在仓库中。已有首段人工初标保留在A包，初标与第二人复核通过JSON交接。

重建需要上述原始训练ZIP、上一实验dataset_inventory.json及收到的首段JSON，Python、PyAV和Pillow；从工作区根目录运行本实验code/build_packages.py --archive <原始训练ZIP> --output <新的交付目录>，再运行code/verify_and_zip.py <交付目录>。输出目录／ZIP已存在时拒绝覆盖。默认路径按本地项目布局，服务器同步后先核对数据路径再复现，不能为分包而让租用服务器闲置。

收到现成包的队友无需安装依赖：完整解压后用Chrome/Edge打开“开始标注.html”，按使用说明导出JSON。分工不等于模型训练／验证划分，事件候选提示不是真值。

## A 份 agent 初标与本地诊断

见 experiments/20261003_A_agent_annotation/实验记录.md。本轮保留前6段，新增余下25段的schema3区间弱标签和只读查看页；不兼容旧schema1工具。页面需要原团队A包放在团队标注_20261003/A_标注包，逐帧图片与视频仍不入Git。

本地CPU诊断需要NumPy/Pillow、原A包data.js和媒体、已有full_lazy公开轨迹及其预测、官方公开manifest/GT、仓库内独立评分器。源数据和SHA在本轮provenance及记录中。checkpoint只存本机runs/，不会随克隆下载；可在新实验副本按记录复现。本轮小模型真实公开轨迹成绩下降，不能作为正式A1或当前候选权重使用。


## 外部对照数据（本地研究）

**2026-10-08纠正：作者标签没有覆盖全视频实际触台，旧全片FP/precision/F1及方案选择门槛不适用。** 原数据与分数保留，覆盖实证和使用边界见 experiments/20261008_external_label_audit/实验记录.md。没有标签不能直接当负样本。

数据使用审计与OpenTTGames外部试测入口见 experiments/20261007_data_usage_audit/实验记录.md。作者页面 https://lab.osai.ai/ ，原test_2视频和标注URL、CC BY-NC-SA 4.0许可、SHA及完整复现命令见记录。原媒体和prepared25_v1不随Git克隆，需要按记录下载并转换，或从已核验的本地传输包同步。转换复用Python/PyAV，官方环境和代码不变。本轮没有用外部数据训练，也未纳入提交资产；单段外部对照不等于官方隐藏成绩或完全排除预训练覆盖。

剩余6段作者测试视频的完整对照见 experiments/20261007_external_batch/实验记录.md。protocol.json 固定数据来源、源码、原有权重、25帧转换和评价规则；212次触台中2次缺少坐标，分别报告空间可评分的210次和全部212次时间匹配。原视频、转换媒体与运行输出不入Git；复现由该实验的 materialize.py 从作者源下载并校验，再用 prepare.py 转换。launch.py 在官方检查通过后运行原方案与候选各一次完整推理；默认入口保持原官方方案。该批次不训练，也不等同官方隐藏评分。

## 官方检测器基础对照（2026-10-08）

完成结果与完整复现命令见 experiments/20261008_detector_foundation/实验记录.md。新显式入口 participant.official_contact_v1.solution:Solution 将原官方球检测器接入同一contact_lazy_v3后处理；运行模块仅依赖内层participant，默认官方入口未切换。只实现乒乓球，不用于联合run_all.sh的两题共同SOLUTION。

沿用官方ball.onnx和既有球台/姿态权重；OFFICIAL_FOUNDATION_CACHE可指定本次新输出下的TensorRT缓存，未指定时在context.output_dir/trt_cache构建。仍需原官方GPU环境、外部视频与原权重，Git不会下载这些资产。protocol_v2.json固定源码、模型与输入哈希；pipeline.py先运行两题官方检查，然后三组各跑外部和公开一次，保存独立输出，launch.py持久化PID/日志/退出码。复现前确认资源未被占用并取得服务器开机窗口，不重复覆盖full_v2。

本轮外部6段已经评估过，公开15段参与多轮开发，均不称盲测或官方隐藏成绩。旧全片F1差异因标签覆盖问题不能作为改进证据或候选选择依据；公开精度略降的回归结果保留。混合候选尚未采用。原官方导出参数与原始BlurBall预训练在数值容差内一致；对比仍涉及整个检测器包，不能只归因于权重。

## 外部评价恢复入口

详见 experiments/20261008_evaluation_recovery/实验记录.md。新的coverage_gate.py默认只报告已标事件子集召回；完整F1要求覆盖契约、GT/manifest哈希与两遍无预测提示的完整复核证据。已对当前不完整外部GT实测拒绝F1请求；原冻结脚本保留作历史复现，不能继续沿用撤回的门槛选模型。

固定120秒材料和连续片段复核准备.html均是待复核材料，没有生成新GT或新分数。入口目前仅支持全视频，新窗口评价仍需实现和验证边界。原始媒体与新下载小型作者JSON放在datasets/，不随Git下载。当前不需要服务器。
