# 阶段2固定覆盖接收与机制试验复算

核验日期：2026-11-02。执行者：Codex stage2_coverage，本地CPU；无SSH、训练、模型前向和新标注。仅处理允许121开发输入及既有native15记录，没有读取保留33的视频、标签或结果。此文件是本实验覆盖分析，项目状态由主任务统一更新。

## 可用范围与结论

既有封存native15的媒体与121开发池原视频逐个SHA相同，15段3133帧本轮再次实际解码，逐帧原生PTS与两个索引、timeline完全相同，尺寸与帧数一致。因此原生帧号可以不偏移、不重采样地映射回原ID；只是换片段名称，事件对象、来源、已评区和未知区均未改动。

这批证据足以支持一次预先固定机制试验，补充“已声明可评价时间范围内的误报、漏报”比较。它不支持全121的precision/F1，不是独立测试，也不能由映射成功升级成全人工真值。

| 固定范围 | 视频/近似摄影视域族 | 帧数 | 可评价时间/总观测时间 | 触台区间 | 标注来源 |
| --- | --- | --- | --- | --- | --- |
| 旧native15全部 | 15/8 | 3133 | 58.203963/92.966156秒 | 71 | 人12、agent视觉22、复用AI共识37 |
| 预定19与旧native15交集 | 4/4 | 1308 | 27.497667/44.064483秒 | 30 | 人5、agent视觉9、复用AI共识16 |

时间覆盖沿用原封存评价器：相邻原生PTS之间只有两端均可评且不跨显式采集缺口才计已知时间，不猜测末帧持续时间。全部15尚有34.762194秒未知，其中采集缺口0.593633秒；交集4段尚有16.566817秒未知。已评/未知不等于逐帧人工复核通过。

| 原ID | 旧native15 ID | 已评帧/全帧 | 已评秒 | 可评触台 |
| --- | --- | --- | --- | --- |
| 23_001 | TRAIN_REVIEW_001 | 52/69 | 1.960000 | 2 |
| 05_001 | TRAIN_REVIEW_005 | 564/839 | 21.200000 | 21 |
| 20_002 | TRAIN_REVIEW_010 | 172/328 | 2.702700 | 6 |
| 19_004 | TRAIN_REVIEW_013 | 54/72 | 1.634967 | 1 |

交集中的05_001占已评时间约77%，因此4段汇总不能代表全部来源。完整native15也缺少family_06_07_08_12与family_22两个开发族。

预定19共4624帧、120.223514秒，目前只迁移到842可评帧；其余3782帧没有本次接收的封存可评范围。以下15段缺少对应封存timeline：23_006、01_003、15_005、06_007、07_007、10_005、10_001、13_006、13_004、20_001、19_006、21_007、21_004、22_001、22_004。缺口清单保持原来按来源和ID哈希选出的19段，不按候选预测挑负例，也不把旧154标签的“未标”填成负例。本轮不新增人工标签。

## 原始证据与复用资产

以下路径相对于本实验目录：

- runs/coverage_mapping_v001/timeline_native15_original_ids.json：完整固定15段，SHA256 19bf18ffffbd199294f3e70d88a0b0991f6ce8de371eb3471ca3e696fee9349b。
- runs/coverage_mapping_v001/timeline_preselected19_intersection4_original_ids.json：预定19交集4段，SHA256 d359d75d7b3fbe7f648d863152a9fc9b8a46bdc9c9c5317f286120476bd62317。
- runs/coverage_mapping_v001/mapping_proof.json：逐原ID媒体SHA、帧对应、确切已评/未知帧区间、PTS、采集缺口与事件ID。
- runs/coverage_mapping_v001/review_queue19.json：固定19段逐范围缺口；无新增标注。
- runs/coverage_mapping_v001/receipt.json：输入、输出、脚本哈希及再次解码收据。
- runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py：字节不变的原封存评价器，SHA256 051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3。
- runs/coverage_mapping_v001/sealed_source/annotation/timeline.json：原timeline字节副本，SHA256 1eaddefb8544298ffcccd22f279ef916ed87107b1f45fbdbf2e21945435f9fee；原封存协议、封存声明和不确定性闭包记录同时保留。

映射时只改每段顶层clip_id，历史event_id、原始用户意见中的clip_id和证据相对路径保留原样。原human_source_snapshot、30份旧review、selected15原标签和后续覆盖补审JSON存在交付代码包；准确位置及SHA见analysis/coverage_source_evidence_v001.json。

交付图证存放在D:\mCloudDownload\20261027_共同研发起点_v002\02_复核图证_01.zip至04.zip。本轮重新校验4个压缩包SHA及全部316个图证成员的CRC、大小、SHA，均与交付清单一致。更早的30份历史review所引625个旧图像记录明确标为bundled=false，仍只是来源追踪，不能声称这些旧图已随本包提供或本轮重新视觉审定。图证可用性及字节核验不等于标签正确性重新确认。

## 同一封存范围复算

使用本轮真实TensorRT两臂的121完整预测，及唯一0.400秒候选的同缓存重放预测。所有输出frame_id已经过原运行链修正；适配器直接取PTS[frame_id]，没有额外减1、按25FPS换时或改变GT。严格区间命中为主，预先固定的40毫秒扩展仅作诊断；这次两种口径汇总恰好相同。

| 固定范围 | 方案 | TP | FP | FN | 范围内F1 | 未知区排除输出 |
| --- | --- | --- | --- | --- | --- | --- |
| native15已评范围 | S0真实输出 | 53 | 20 | 18 | 0.736111 | 59 |
| native15已评范围 | S1真实输出 | 64 | 23 | 7 | 0.810127 | 62 |
| native15已评范围 | S1固定400ms缓存候选 | 60 | 12 | 11 | 0.839161 | 56 |
| 19交集4段已评范围 | S0真实输出 | 23 | 6 | 7 | 0.779661 | 32 |
| 19交集4段已评范围 | S1真实输出 | 29 | 6 | 1 | 0.892308 | 32 |
| 19交集4段已评范围 | S1固定400ms缓存候选 | 28 | 4 | 2 | 0.903226 | 32 |

这是“减少误报、同时增加漏报”的取舍：完整native15已评范围较S1少11个FP，同时少4个TP，F1提高约0.0290。TP下降出现在family_10、family_13、family_17_20、family_21；这些族各少1个TP，对应FP分别少1、1、7、2。其余4族在这个固定覆盖范围的TP/FP/FN不变。

所以不能单用121已标正例召回下降断言整体精度全面变差，也不能凭已曝光、覆盖不均的15段范围内F1上升采用候选。是否进入下一轮应遵守已经预先冻结的试验门槛，并保留两方面证据。全121中未匹配已标正例的输出仍不能自动计FP。此报告不作候选采纳决定，也不提供比赛分数或完整推理速度。

本表S0=53个TP与旧交付CPU结果52个TP不同，S1未知输出62与旧63也不同；本次按本轮实际TensorRT预测重算，没有复制旧CPU数字。不能把两后端的差异混算成算法净收益。

原始结果见runs/coverage_evaluation_S0_real_v002、runs/coverage_evaluation_S1_real_v002、runs/coverage_evaluation_S1_time400_cached_v002；每个目录保存两个固定范围、两种固定容差的完整结果、适配后的预测及哈希收据。小型合并结果为analysis/coverage_fixed_scope_result_v001.json。

## 验证与复现

原封存评价器28项测试通过。用全部3133原生帧作为合成输入，在严格和固定40毫秒两种口径下，原ID改名前后的全部实际评价结果一致；这是评价映射检查，不是模型精度实验。结果见runs/coverage_validation_v002。首次比较脚本把嵌套历史用户意见clip_id也改名而产生断言失败，原映射按设计保留了历史意见，因此修正比较口径后通过；失败说明保存在coverage_validation_v001，未改原标注或原评价器。

Windows执行时使用UTF-8，并保留每次新的输出目录。生成映射：

python -B code/coverage_map_sealed_native15.py --workspace D:\mCloudDownload --source-package C:\Users\user\AppData\Local\Temp\shared-start-intake-20261028-adilekb6\shared_start_v002 --native15-root D:\mCloudDownload\experiments\20261026_pipeline_generalization_refactor\cache\native15 --av-library C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps --output runs/coverage_mapping_NEW

复算单个方案：

python -B code/coverage_evaluate_fixed_scope.py --workspace D:\mCloudDownload --mapped-assets runs/coverage_mapping_v001 --predictions <实际121开发预测.jsonl> --arm <方案名> --output runs/coverage_evaluation_NEW

适配器只允许121开发ID，要求显式范围、封存评价器和timeline哈希匹配；不会读取保留33，不会按成绩修改范围或容差。

评价适配器v002在解析事件JSON前增加ID元数据筛查，阻断混合历史文件；三臂在新目录重算，与保留的v001结果完全一致。
