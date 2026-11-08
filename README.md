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

2026-11-08[旧／新引擎单批对照](experiments/20261108_engine_runtime_pair/实验记录.md)已完成本地准备，尚未服务器运行：复用上轮独立主版与两份固定engine，公开15各跑一次并取4个真实模型输入窗口，另16次同张量前向。只作运行归因，不训练/评分或替换候选；约32KB增量包及外部资产SHA见该实验data/plan_v001.json。此项最多一批，不循环追历史分数。

2026-11-08当前优先交付候选为MASKED_TABLE_V001，CHANNEL_TABLE保留备选。[独立运行包准备与验收](experiments/20261108_main_release_readiness/实验记录.md)、[运行说明](experiments/20261108_main_release_readiness/交付说明.md)固定了官方原包、冻结代码/权重来源和SHA。统一显式入口`participant.release_main_v001:Solution`在乒乓球引用主版、篮球引用原官方实现；默认未换，尚未提交比赛。三次空缓存/暖缓存/篮球完整运行通过，冷暖102输出相同；旧参考101输出未等价复现，当前53.9/53.5FPS，算法未变，物理GPU与新引擎变化仍待受控归因。状态为inconclusive，不能宣称正式交付全部通过；正式平台入口选择仍待实际证据。视频、权重、运行包不入Git，克隆后须恢复记录所列外置资产，结果见analysis/round_summary_v001.json。

2026-11-08[姿态读帧重叠候选](experiments/20261108_pose_overlap_channels/实验记录.md)已完成公开15 ABBA：串行53.9/54.7、预取54.0/54.4FPS，四次输出和105目标RGB/PTS相同。入口`participant.pose_overlap_v001.solution:Solution`有姿态阶段约2秒局部节省，但完整推理无收益，未采用，已测姿态版仍为pose_decode。准备入口`code/prepare_overlap_packet.py`复用上一轮封包及外置权重，资产SHA见`analysis/packet_preparation_v001.json`；实测、资源与归因边界见`analysis/overlap_runtime_result_v001.json`。三通道损失诊断见`analysis/channel_losses_summary_v001.json`，尚未重训新算法。证据已取回并关闭SSH，完整缓存、媒体、逐帧结果和ZIP不入Git。

2026-11-07[姿态取帧提速与三通道对照](experiments/20261107_pose_decode_channels/实验记录.md)已完成公开15 ABBA实机。入口`participant.pose_decode_v001.solution:Solution`仅替换姿态RGB读帧为FRAME/4，完整推理旧46.0/45.7→新54.1/53.1FPS，四臂105目标RGB/PTS与101输出相同；保持79TP/20FP/13FN，新版本地总分87.4192。姿态分支后续用此入口，优先研发候选仍MASKED_GAP。运行包由本实验`code/prepare_reader_packet.py`复用上一轮packet_v002资产构建，路径/SHA见`analysis/packet_preparation_v001.json`，实机结论见`analysis/reader_runtime_result_v001.json`。三通道替代只完成121来源留出缓存重放，599/156/81、时间F1 83.4843%，未部署或采用；复现依赖固定协议所列原生观测、三通道缓存及旧十折模型，不能用全121部署权重代替。小型结果见`analysis/channel_fallback_summary_v001.json`。媒体、模型、全量帧级记录和ZIP保留外部，服务器任务结束且证据已取回。

2026-11-07[姿态＋补漏运行接入](experiments/20261107_pose_gap_runtime/实验记录.md)已完成公开15 ABBA实机：显式入口`participant.pose_gap_v001.solution:Solution`保住79TP、误报24→20，但FPS48.1/46.7、速度抵消精度收益，仍未替换缺测优先候选。正式包为`runs/packet_v002`；`code/prepare_runtime_packet.py`从封存缺测包装配独立工程，外置原模型、姿态权重及部署小头由`analysis/packet_preparation_v002.json`的路径/SHA关联。121三通道取证也已完成，诊断可用性不等于准确率，简单平均尚无采用依据。共享结果见`analysis/round_summary_v001.json`，媒体、权重、缓存、逐帧批量结果和ZIP不入Git。服务器任务已结束，后续本地准备见STATUS。

2026-11-07[33段固定七版比较](experiments/20261107_confirmation33_fixed_comparison/实验记录.md)已完成，优先研发候选转为`participant.masked_gap_v001.solution:Solution`，固定DENSE_UNION保留备选。对应运行源在`experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant`，完整代码/模型身份由比较实验`candidates_v001.json`和`analysis/selection_v001.json`关联；媒体、权重与运行包不入Git。33只作固定版本评估取舍，不训练；缺测新增XY仍需验收，未定为最终提交版。旧终版保留强参照，不能忽略其历史训练/验证重叠。另一个[姿态分支](experiments/20261107_pose_event_evidence/实验记录.md)已补齐263帧、完成121全输出来源留出重放，尚未部署或参与33选型。服务器任务已完成、结果已取回；当前以STATUS和两份实验记录中的完成节为准。

2026-11-05[当前帧桌面取证原型](experiments/20261105_current_frame_table/实验记录.md)完成固定10段两臂：125个输出完全一致，但CPU解码＋GPU/TRT下69.3→44.3FPS，134目标仅6可用、旧同帧26处只保住6，无新增覆盖，暂不接入筛选。入口`participant.current_frame_table_v001.solution:Solution`位于该实验`versions/v001/participant/pingpang/participant/`；它只记录事件帧台点与固定strict＋repair几何，不改事件。原GPU批次因7段解码帧数超出原生长度失败，后续CPU批次使用同一只读bundle；两种运行口径分开记录，详见[运行说明](experiments/20261105_current_frame_table/运行说明.md)。外部框架、媒体、原台点与ball/player模型、密集/窗口部署权重的路径/SHA见analysis/packet_preparation_v001.json，实际结果见analysis/table_probe_result_v001.json及analysis/server_execution_v001.json；数据/权重/ZIP不入Git。当前研究候选仍是密集＋窗口，下一步先核固定四帧真实单张/批量输出与原图，尚未实施；服务器任务已完成，33与公开15未用。

2026-11-05[保留局部判别的上下文修正](experiments/20261105_local_context_events/实验记录.md)完成固定十来源80轮与8次预定时间评分。新组合586TP/203FP/94FN、严格F1 79.7822%，旧合并同586TP而仅141FP，故保留研究证据、不部署；没有全121部署权重或新的公开完整FPS。新源码在该实验`versions/v001/participant/pingpang/participant/local_context_v001`，训练复用上轮17028候选缓存及11月4日各来源折旧局部权重/原归一化；外部输入、源码及模型SHA见analysis/training_plan_v001.json和analysis/comparison_v001.json，原始数组/折权重/逐条输出不入Git。模型初始及冻结机制已核验，准备好的121 Runtime脚本未运行。下一阶段转向轻量可靠桌面取证，依据现成121空间投影的有限统计，尚未实现新取证原型；当前主研究版本仍是下条密集组合，窗口固定实测对照，3D保留暂停，保护33未用。

2026-11-05[可靠观测全覆盖与中心事件重构](experiments/20261105_coverage_aware_events/实验记录.md)完成十来源研究、一次全121部署拟合及公开15三臂实机。新组合补回9个原无候选触台，但121严格时间F1 83.0946%仍略低于旧合并83.2978%；公开窗口/旧合并/新合并总分86.4594/84.1441/86.5052、FPS66.9/66.6/64.6，新组合79TP/24FP/13FN。继续保留新组合作主研究候选、原窗口作固定实测对照，不宣称泛化已胜出。新模块在`experiments/20261105_coverage_aware_events/versions/v001/participant/pingpang/participant/dense_context_v001`，组合入口`participant.dense_context_v001.union_solution:Solution`。下一步保留覆盖并研究旧二维局部判断与上下文的直接协同。克隆后仍需原官方框架/环境、媒体、ball/player资产、已有原生缓存及旧/新权重，具体路径、SHA与命令见[运行说明](experiments/20261105_coverage_aware_events/运行说明.md)、analysis/packet_preparation_v001.json及analysis/server_execution_v001.json。111证据已取回、GPU空闲、SSH关闭并提醒关机；媒体、权重、数组和运行ZIP不入Git，保护33未用、空间暂停。以下为各轮历史状态，以本条和STATUS为最新进展。

2026-11-05[保留独立专家的分歧融合](experiments/20261105_disagreement_fusion/实验记录.md)完成24次来源隔离专家交叉训练、10次融合训练和121原生重放。新版583TP/184FP/97FN、严格F1 80.5805%，保住原合并45/51个额外命中，但新增误报过多，暂不做部署拟合或服务器运行。候选模块在`experiments/20261105_disagreement_fusion/versions/v001/participant/pingpang/participant/event_disagreement_v001`；现有权重是各来源折的研究权重，尚无全121部署融合权重，不能把Solution入口当作现成比赛交付。输入复用父实验的121原生轨迹、8466特征/窗口及原局部监督；模型、数组、媒体、依赖ZIP和批量输出不在Git，完整命令、外部路径/SHA与数值门边界见实验记录和analysis。下一步复用交叉预测，将原输出过滤与新增/换帧判断分开；当前窗口运行候选、稳定P1/AUTO2、空间暂停和数据用途不变。

2026-11-05[局部与窗口联合事件判断](experiments/20261105_joint_event_context/实验记录.md)完成121来源留出、固定部署及公开15三臂实机。新联合开发F1 82.7225%高于窗口81.6794%，但公开同批窗口/合并/联合本地总分86.4594/84.1441/83.5487，FPS64.8/62.8/67.4；新联合未保住召回，保留研究，窗口仍为当前实测运行候选。下一步保留两条独立分支研究分歧判断。新源码位于`experiments/20261105_joint_event_context/versions/v001/participant/pingpang/participant/event_joint_v001`，入口`participant.event_joint_v001.solution:Solution`，资产恢复与命令见[运行说明](experiments/20261105_joint_event_context/运行说明.md)。外部观测/特征、依赖ZIP和权重不入Git，路径/SHA、完整记录及数值门边界见实验记录和analysis。111证据已取回，GPU空闲、SSH已关闭并提醒关机；空间暂停，稳定P1/AUTO2与官方默认不变。以下条目保留历史状态，以本节首条及STATUS为当前进展。

2026-11-05[合并误报归因与完整视频对照](experiments/20261105_union_event_decision/实验记录.md)已完成三臂公开15实机：旧完整二维81.8074分/62.8FPS、新窗口86.4594分/67.7FPS、固定合并84.1441分/67.9FPS，均为已曝光公开集本地复算。新窗口作为主研发候选，显式入口`participant.event_window_v001.solution:Solution`；固定合并`participant.event_union_v001.solution:Solution`保留研究，稳定P1/AUTO2及官方默认不变。源码在本实验`versions/v001/participant`，原旧/新小头、原生缓存、公开视频、依赖ZIP及原ball/player资产不在Git，路径/SHA与实际命令见该记录、`analysis/deployment_fit_v001.json`及`analysis/packet_preparation_v001.json`；服务器原始运行/回收路径见`analysis/server_execution_v001.json`。三臂均完成，GPU空闲并提醒关机。下列条目保留各轮当时状态，以本节最新记录及STATUS首条为当前进展。

2026-11-04[完整二维事件存在/定位重构](experiments/20261104_event_presence_location/实验记录.md)完成121十来源各80轮训练及独立Runtime重放。严格时间F1旧完整二维78.3282%、新窗口81.6794%、固定两路合并83.2978%；单模型与合并保留研究候选，完整视频速度尚未测量。新源码在该实验`versions/v001/participant/pingpang/participant/event_window_v001`；原生观测、原标注、父候选特征及十折checkpoint不在Git，路径、SHA和命令见记录与`analysis/comparison_v001.json`。全121部署权重及合并Runtime尚未完成，不能直接运行新Solution作为比赛交付。下一步集中准备完整视频准确性与速度对照；空间版暂停，P1/AUTO2稳定对照不变。

2026-11-04[完整事件链空间提速与二维取舍](experiments/20261104_spatial_runtime_cost/实验记录.md)已完成四臂真实公开15对照。完整二维为下一轮主研发候选（本地总分81.8074，62.8FPS），加速空间保留互补研究（72.5625，30.5FPS），P1/AUTO2保持固定稳定对照；未改官方默认或提交比赛。新源码位于该实验`versions/v001/participant`；依赖原官方/P1快照、公开视频、ball/player/table/lifting及带SHA的空间/二维部署权重，详细资产与命令见[运行说明](experiments/20261104_spatial_runtime_cost/运行说明.md)。媒体、权重和运行包不在Git。以下条目保留各阶段当时状态，以STATUS首条及上述新记录为当前进展。

2026-11-04[桌面/3D事件上下文](experiments/20261104_spatial_event_context/实验记录.md)完成121取证、十来源训练与独立Runtime复现，严格时间F1 80.3089%，保留研究版本。外部媒体、公开权重、每折模型、依赖与运行包SHA及复现命令见记录；尚未形成完整比赛Solution或全121部署权重，稳定对照不变。

2026-11-04已完成[原生候选、区间学习和最终选帧子系统](experiments/20261104_event_decision_rebuild/实验记录.md)，含121十来源OOF和独立Runtime复现。它是研究版本，尚未形成完整桌面/3D接线与全121部署权重；数据、模型、复现命令和指标限制见记录。

2026-11-04研发主线调整为承接第二条线完整能力的候选、事件判断与选帧重构，先复用队友已有阶段和冲突诊断。官方＋P1继续作为稳定运行对照；旧完整static是固定历史能力参照，不直接继承受限训练权重。本轮整链重放代码、允许数据范围、外部缓存及权重依赖、真实结果见[整链重构记录](experiments/20261104_full_chain_rebuild/实验记录.md)。尚未替换默认或交付新可部署方案。

2026-11-02起，本方以[官方＋固定P1](experiments/20261102_research_foundation/实验记录.md)为主研发起点，显式入口`participant.p1_entry:Solution`；官方S0为固定对照，旧完整static保留为历史强对照。独立runtime、原包与交付来源、资产哈希及当前验收状态见该实验记录。源码和小型清单进入Git，视频／权重按原包及清单恢复；克隆后不等于完整运行资产已齐全。当前数据为121开发、原confirmation33保留评估、公开15开发参考；每小轮一并检查效果与成本。未替换共享默认或队长镜像，不因选择研发起点而宣称精度／泛化／正式提交验收通过。

旧[固定位置反复伪球v001](experiments/20261021_static_revisit/README.md)源码仍为`experiments/20261021_static_revisit/versions/v001/participant`，入口`participant.static_revisit_v001.solution:Solution`，源码冻结39a6ee0。历史同批公开本地总分89.456845、53.2/58.3FPS，不是隐藏成绩；跨次漂移与同批贡献边界见[复现审计](experiments/20261021_runtime_drift_audit/实验记录.md)，不拿历史结果与新后端直接相减。当前状态以STATUS首条为准。

### 历史候选复现记录（非当前交付入口）

以下v006文字为2026-10-15收尾时的历史记录：

本分支的v006工作已收尾归档，源码保留在experiments/20261015_z_auto_trial/versions/v006，默认入口适配在experiments/20261015_v006_delivery/versions/v001。[收尾说明](experiments/20261015_v006_delivery/收尾说明.md)记录官方联合脚本完成、原历史对照失败及同引擎补充对照通过的边界。原始服务器日志尚未取回，不标正式提交验收全部完成。完整代码和6资产ZIP留在本地，路径/SHA见analysis/closeout_receipt.json；Git只含源码和小文档。原默认与已采用2D保持。用户指定的队友e05_z_gap_final已从main/eee0bb3接收，[审阅记录](experiments/20261015_e05_z_gap_audit/实验记录.md)建议其作为下一研发基线；本轮仅本地审阅，未合并或切换默认。

先阅读 experiments/20261002_sg_timefit/实验记录.md。当前显式入口为participant.contact_lazy_v3.solution:Solution，按需姿态查询继承内层table_contact_v2模块与三个原有权重，不需要experiments/作为运行依赖。新配置为participant/pingpang/participant/configs/contact_lazy_v3.json，冻结v2配置哈希；三个权重位于同层weights/table_contact/，来源和SHA256见上一轮20261002_contact_geometry/analysis/packaged_weights.json。本轮没有训练或更换模型。篮球同名入口转接原官方参考Solution。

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

## 154段区间监督接触分类先导

本轮已完成真实特征提取与三种子训练，尚未接入正式预测；当前V002交付不变。源码、数据/权重SHA、88/33/33分组、复现命令及指标边界见[实验记录](experiments/20261016_event_verifier/实验记录.md)。克隆仓库不含原154视频、新标注JSON、逐段NPZ或训练checkpoint；需按记录恢复原资产及pilot_v001_results.tar.gz（SHA见analysis/pilot_result_receipt.json）。仅复核现有训练可复用该包，不必重新GPU提取。不要把内部规范片段predictions.jsonl用于比赛提交。


## P1时间间隔与等价PTS并行（2026-11-02）

本轮代码、固定协议、局部覆盖证据和原生121对照见[实验记录](experiments/20261102_p1_time_selection/实验记录.md)。独立运行候选为versions/pts_v001，主算法仍固定P1，仅新增AUTO2同步PTS解码。Git不含原视频、两任务原ONNX、原始检测流、完整标注、复核图证或批量输出；按阶段1和本轮manifest的路径及SHA恢复，不生成替代资产。原模型来自participant.zip；runtime54父文件加3新增的完整清单纳入Git。原生121素材与已建TensorRT engine的服务器引用、有限ABBA命令及哈希见code/pts_server_runbook.txt。400ms算法对照未采用；运行包仅用作工程验收，不是比赛提交包。

本轮ABBA已完成并逐项验收：固定P1＋AUTO2采用为后续研发工程版本，显式入口participant.p1_pts_parallel:Solution；121原生视频输出保持，诊断推理平均耗时减少7.39%。真实证据及失败验证器修正见同一实验记录；官方默认入口和比赛提交未改。


## 完整空间事件推理候选（2026-11-04）

显式入口为 `participant.event_expert_fusion_v001.solution:Solution`，本轮版本及复现见[实验记录](experiments/20261104_event_expert_fusion/实验记录.md)。已完成121开发池一次固定80轮部署拟合、冷却前候选接线及公开15完整GPU对照：准确性45.49→57.11/75，推理65.8→19.1FPS，本地总分70.49→66.98，保留研究版本；稳定入口仍P1/AUTO2，官方默认和保护33不变。

克隆不包含原视频、完整训练缓存、各折/部署权重、公开桌面/lifting权重、官方ONNX和本地依赖ZIP。按本轮 `analysis/inference_dependencies.json`、`analysis/deployment_fit_v001.json` 及运行包清单的路径/SHA取得这些资产；小模型可按冻结训练计划从合法121数据复现。推理源码全部位于内层participant；新入口会读取原视频真实PTS，并在EOF重新解码计算空间证据，完整成本必须通过官方runner实测。
