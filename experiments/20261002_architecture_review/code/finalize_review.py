"""Record the architecture verdict, evidence, and bounded next experiment."""
import hashlib,json,subprocess
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_architecture_review'
def read(p):return json.loads(p.read_text())
def dump(name,data):(EXP/'analysis'/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
def main():
    stage=read(EXP/'analysis/stage_summary.json');cases=read(EXP/'analysis/case_summary.json');pair=read(EXP/'analysis/cached_model_comparison.json')
    assert stage['selected_observations']['matchable_gt']==91 and stage['final']['matchable_gt']==72
    assert cases['counts']==dict(fn=20,fp=29)
    assert read(EXP/'analysis/official_integrity.json')['all_unchanged']
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    visual=dict(reviewed_at=now,reviewer='Codex',method='Visually inspected all 10 CPU-decoded contact sheets: 20 FN and 29 FP, three sampled frames per case. No new human-reviewed training labels.',limitations='Three sampled frames and scaled crops cannot determine every physical cause or adjudicate GT. Magenta is a fixed reference coordinate, yellow is the detector output at the displayed frame.',observations=[
        dict(cases=['FN01','FN05','FN08','FN12','FN13','FN16'],finding='All six window failures have missing neighboring ball observations in the cache; images show fast motion, player proximity or partial occlusion in some cases. Occlusion is not independently established for all six.'),
        dict(cases=['FN02','FP02'],finding='True candidate around frame25 loses to accepted frame21; sampled images place the latter near a racket/player. Suspected racket-versus-bounce confusion, not an adjudicated new label.'),
        dict(cases=['FN06','FP10','FN07','FP12','FN09','FP14','FN15','FP22'],finding='Paired misses/false events show why deleting a false event after NMS does not restore a previously suppressed bounce.'),
        dict(cases=['FN19','FP27'],finding='Prediction at146 is temporally within one frame of GT145 but has >50px position error. Raw145 could match and was suppressed. Event time and coordinate must be chosen jointly.'),
        dict(cases=['FP03','FP04','FP08','FP09'],finding='Their videos v000019 and v000047 have no confident agreeing table bounds. This is a recorded fallback, not proof that all four would be safely removed by a stronger table model.'),
        dict(cases=['FN14'],finding='At GT79 the detector is absent; selected point78 is50.89px away, while an alternative at78 is within50px. The all-candidates92/92 diagnostic includes this marginal boundary case; it is not evidence of a perfect detector.')])
    dump('visual_review_notes.json',visual)
    protocol=dict(status='DESIGN ONLY; no training or production inference executed in this review',decision='Retain detector/official scaffold; compare a learned temporal event module to frozen current rule module. Allow uncertain/gapped frames, avoid upstream hard gates that cap recall.',
        data=dict(source='Existing official154-video training pool; events must be annotated. Original15 public videos remain development diagnostics.',split='Audit source-match identity first; freeze event train/development/confirmation groups before labeling-driven selection; preserve existing detector split history. Existing directory IDs alone do not establish independent matches.',labels=['video_id','original_frame_id','timestamp','event_type=bounce/racket/other/uncertain','bounce_x','bounce_y','visibility','review_status','source_match_id'],truth='Manual review/adjudication; current predictions may propose review locations but cannot be used as truth. Uncertain annotations are masked for training and reported separately; do not silently drop hard validation events.',fps='Training clips have mixed frame rates. Use timestamps or explicitly resample derived copies to25fps with recorded frame mapping; preserve raw videos/annotations. No unconditional fid-1.'),
        candidates=[dict(id='A0',name='Frozen current baseline',training=False),dict(id='A1',name='Small temporal network over ball/geometry features',input='Normalized xy, actual time deltas, confidence, observation masks, velocity features, table-relative position/reliability; dense original frames, not only old impulse candidates.',starting_architecture='Small1D temporal convolution, a single preregistered context around0.5s; width/depth fixed before validation. Missing frames represented by masks, not compressed out. Future context allowed by finish_video contract.',output='Per-frame bounce/racket/other score; associate event frame with coordinate evidence. Calibrate selection only on event development split.'),dict(id='A2',name='A1 plus local image context',condition='Only if A1 fails on reliable-trajectory racket/bounce ambiguity.',input='Small ball/table-neighborhood crops or reused detector features; measure whether visual information adds accuracy per compute cost. No wholesale TTNet transplant.')],
        model_pair='For a shortlisted event head, compare initial BlurBall and epoch8 under identical event code, table/pose settings, videos and full-run timing. Do not select checkpoint using public score repeatedly.',
        gates=dict(before_training='Approved-source labels, fixed split manifest, annotation sample adjudication, config and seed saved; no dependency upgrades.',pilot='Verify label/frame alignment and that dense event head can score cases excluded by old windows/impulse gates. No production adoption from training loss.',adoption='Whole-video event matching:25*sum(angleF1), precision/recall/FN/FP, paired case regressions, and measured total score. Fixed validation before public check. Use paired source-group bootstrap as uncertainty description; small number of groups limits precision.',runtime='Official full flow; >50fps target and<24GiB per card,<1GiB outputs,<7200s total. Current rough additive headroom3.1ms/frame is not a guarantee.',stop='If neither A1 nor A2 improves independent event validation within the agreed data/compute budget, retain A0; examine data/annotation or detector gaps instead of adding public-set rules.',checkpoint='Keep frozen baseline and explicit alternate entry; switch official default only with user authorization.'),
        unresolved=['How many independently sourced events can be annotated reliably','True source-match identities of numeric training groups','Accuracy and speed of A1/A2 are unmeasured','Pretrained-data overlap remains unknown'])
    dump('next_experiment_protocol.json',protocol)
    sources=[dict(title='用户提供的赛题详情',path='inputs/赛题详情.md',sha256=hashlib.sha256((EXP/'inputs/赛题详情.md').read_bytes()).hexdigest(),status='Local supplied rules; website fetch failed this review'),dict(title='BlurBall author repository',url='https://github.com/cogsys-tuebingen/blurball',checked='2026-10-02',use='HRNet multi-frame/blur-aware architecture, MIT code, published weight links; current project already uses it'),dict(title='TTNet original paper',url='https://arxiv.org/pdf/2004.09927',checked='2026-10-02',use='Joint spatial detection and temporal event spotting;9 frames at120fps. Source metrics are not contest metrics.'),dict(title='TrackNetV3 author repository',url='https://github.com/qaz812345/TrackNetV3',checked='2026-10-02',use='Shuttlecock tracking and trajectory repair; different domain and task, not a drop-in bounce solution')]
    dump('sources.json',sources)
    report=f'''# 当前方案架构评审与下一阶段实验设计

完成时间：{now}（Asia/Shanghai）；评审者：Codex。基准提交：7a6c632f880dc68f7b297956cb5d20926a7d3c8f。状态：评审完成，未训练、未修改比赛算法、未切换默认入口、未正式提交。服务器上原有 experiments/20261002_event_diagnosis/实验记录.md 的未提交删除保持原样，不纳入本次提交。

## 评审结论

**当前最有依据的主线是保留可替换的球检测器，把“触台候选生成与排序”升级为能处理缺失观测、并学习事件区别的模块。现有证据不支持现在就全面更换球检测网络或转做3D。**当前81.27分方案作为冻结对照保留；它证明工程已跑通，尚不能当作最终架构或隐藏集水平。

最关键的新证据：当前缓存中的球观测能为92个有效GT中的91个提供符合±1帧、50px条件的候选，最后仅72个命中。20个漏报中，8个在排序去重中丢失，6个在轨迹窗口阶段丢失，4个在速度/转向规则阶段丢失，1个在独立轨迹检查阶段丢失，1个在选定球观测阶段就不可匹配。**这是损失发生的位置，不是独立根因分配**：6个窗口失败均伴有附近漏球，球模型与事件模块存在耦合。

因此，“全部是球模型太弱”和“只改后处理就能全部找回来”都超出了证据。当前最大可见问题是球检测结果与触台任务之间缺少可靠、任务驱动的连接；需要有标签的事件级实验来决定下一步。

## 1. 评审依据与边界

- 官方约束来源：用户提供的赛题详情，快照及哈希见 inputs/赛题详情.md、analysis/sources.json。官网本轮抓取失败，未声称核验了最新公告。
- 输入1920×1080、25fps，输出原始帧号和像素落点；三角度F1各占25分，速度50fps以上25分。两卡4090，固定基础依赖，单卡显存<24GB，输出<1GB，总时长<7200秒。
- 正式评测隐藏集不可见；当前15段/2109帧/92个有效GT已用于多轮开发。评审使用的分数是独立本地复算，忽略点吸收方式是既有本地假设。不能作独立泛化保证。
- 官方允许整体替换内层参赛者实现，框架保持原样；用户额外要求保留原官方文件。评审验证原ZIP68个文件哈希均一致。正式候选仍需按平台方式一落实默认入口/配置；显式模块自测通过不等同已提交。
- 原始代码与数据只读，新增内容限本评审目录及STATUS索引。GPU检查显示双4090空闲，本次所有诊断和视频取帧均在CPU完成。

## 2. 当前实际架构

原始帧 → 三帧BlurBall热图 → 每帧按热图质量总量选一个球点 → 清理孤立异常并按缺失切段 → 两侧窗口的速度/转向判据 → 球台矩形范围 → 独立轨迹支持 → 手腕否决 → 按启发分排序、6帧邻域去重 → 输出原始观测坐标。

球模型为已微调epoch8；球台为SSDLite epoch4；姿态为COCO KeypointRCNN。最新contact_lazy_v3只优化姿态查询调度。推理源文件位于内层participant/，源码可独立替换；当前结构并没有锁死为官方示例算法。

主要设计限制：

1. 热图多候选、模糊方向/长度已经保存在轨迹中，但事件规则主要消费单个xy和置信度。丢弃信息可能有代价，不过本批数据仅一个GT的原选点不可匹配，不能因此优先投入复杂多目标关联。
2. 长于1帧的缺失会切段；每段前后需有足够邻点，插值点也不能作为事件输出。真实触台可能已经被检测到，却因前后漏球永远无法进入后续分类。
3. 使用固定图像y速度突变和转向判据。二维投影、25fps采样和缺失邻点会改变这些量；规则不是在触台标签上学习得到的。
4. 当前分数混合检测置信度、转向和速度突变，表示启发排序，不是触台概率。强烈的击球动作可以压过附近真实触台；把所有动作变化当同类再去重会产生漏报。
5. 球台矩形和手腕距离是辅助证据，不能完整区分触台、击球和飞行。矩形也不等同桌面四边形或3D接触关系。

## 3. 对全部92个有效GT逐阶段回放

采用上轮完整v2对照的轨迹与全量姿态缓存，因为最新按需版省略了被抑制候选的姿态。回放逐视频断言事件与生产v2完全相同，15段均通过；最新候选的事件帧集合也逐视频一致。两次GPU运行坐标存在小数差异，本评审明确固定同一份控制缓存。

下表“可匹配GT数”指该阶段现有候选中，用GT进行最大一对一匹配能找到的数量；候选集通常有大量误报。它只用于定位信息在哪里丢失。

| 阶段 | 候选/观测数 | 可匹配GT /92 | 相较上一阶段丢失 |
| --- | ---: | ---: | ---: |
| 每帧选定球观测 | 1717 | 91 | 1个从这里已不可用 |
| 孤立异常清理后 | 1716 | 91 | 0 |
| 满足两侧窗口 | 1466 | 85 | 6 |
| 速度变化/转向候选 | 341 | 81 | 4 |
| 球台过滤后 | 276 | 81 | 0 |
| 独立轨迹支持后 | 270 | 80 | 1 |
| 手腕过滤后 | 263 | 80 | 0 |
| 排序去重后的实际输出 | 103 | 72 | 8 |

最终103条中72命中、29误报、2条按本地忽略规则中和，漏报20。详见analysis/stage_summary.json、stage_per_video.json、fn_cases.json、fp_cases.json。20条FN都有具体帧、前后观测、各阶段候选及阻塞原因；29条FP都有最近GT和姿态证据。

保留全部4732个热图候选时，92个GT均有匹配机会；其中新增的唯一机会是v000094/79：第78帧选定点离GT50.89px，另一个候选在50px内，而79、80帧未检出球。**这不是100%检测精度，更不是100分方案**，只是当前宽松匹配容差下的GT辅助诊断，且该额外机会接近阈值边界。

如果只允许在最终103条结果上删除错误，不新增、移动事件，理想情况下精度最多65.7846/75；若允许在手腕过滤后的263个候选中理想选择且暂不限制去重，诊断上界69.4174/75。这些值假设提前知道GT，不能当可实现成绩，更不能推广到隐藏集。它们说明：只修最终输出与重新设计候选生成，能探索的空间不同。

## 4. 样例、耦合与误报证据

- v000001/87的原始球点离GT约10.34px，但85、86帧没有球，87、88落在新轨迹段开头，没有可用前侧窗口。类似窗口问题共6例，其中v000066/2还位于片段开头。
- v000010/25附近的真候选被第21帧较高启发分压掉；v000057/10被第6帧压掉；v000066/74被第78帧压掉。图片中部分阻塞事件位于持拍者附近，支持“击球与触台混淆”的假设。
- v000106/145被第146帧压掉；146与GT的帧差虽在容差内，坐标却超出50px。单独优化事件时间或坐标不足以保证匹配，二者要共同选择。
- v000019与v000047没有得到两次一致的可靠球台检测，执行了保留候选的回退。它们共4个FP；不能未经对照就认定改好球台能安全删除全部4个。
- 全部29个FP中，按最近GT的时间/位置关系可描述为2个位置近但时间超差、1个时间近但位置超差、26个其他未匹配事件。这是描述性分类；三张抽帧不足以确认每个物理原因，不能把26个全标成球拍接触。

已目检analysis/visual_review/下全部10张接触图（20FN、29FP）。紫色十字为固定事件参考位置，黄色圈为对应显示帧的检测位置；它们不是新增标注。目检结论和不确定性记录在analysis/visual_review_notes.json。

## 5. 当前球模型是否选错？

此前8轮微调的内部10像素球心命中率从95.22%降到89.09%，热图MSE却下降。epoch8是已训练轮次里最好，包含初始权重时最好的仍是初始权重。训练监督从上游模糊线段变为比赛球框中心，缺失标签被屏蔽；不能把loss下降直接解释为模型全面进步。原记录已如实披露这些差异。

本次补做了同后处理的历史缓存比较：初始权重与epoch8的推理源码逐字节相同，均step1、阈值0.7、batch4、FP16；球台缓存相同，两边都不启用姿态。

| 相同流程的缓存诊断 | 初始预训练 | 微调epoch8 |
| --- | ---: | ---: |
| 原选球点可匹配GT | 91 | 91 |
| 窗口可匹配GT | 88 | 85 |
| 球台+独立支持后候选可匹配GT | 84 | 80 |
| 同一排序去重后的TP / FP / FN | 71 / 40 / 21 | 72 / 32 / 20 |
| 同一无手腕流程精度/75 | 52.9301 | 55.1408 |

初始权重有更多触台候选机会，当前规则最终却选得更差；微调权重与现有规则组合更好。**这说明检测器与事件头的兼容性需要共同验证，无法凭一个中间指标直接选模型。**当前不切回初始权重。事件模块升级后，应把两个权重放进同一次完整配对对照。上述是不同日期的缓存、无姿态比较，没有新测FPS，也不代表完整候选优劣，见analysis/cached_model_comparison.json。

## 6. 数据与训练架构的缺口

训练包154段、23690帧，标注提供球/球台/人物框，没有触台、击球或可靠可见性标签。现有球模型内部划分是121段训练、33段验证，验证目录03/08/11/15/23；目录号尚未核实为独立比赛，初始预训练数据重叠仍未知。微调和球台检测有内部选择过程，但最新事件规则没有独立的事件验证集。

下一阶段最大的前置投入是**可信事件标注和按来源划分的验证数据**。不能用当前算法输出当真值再训练一个模型来证明自己正确。可用预测帮助定位待审核片段，但完整视频仍需核对漏掉的触台，并记录击球、模糊/遮挡和无法判定的样本。

训练视频帧率并不统一，25/30fps及其它时间基都存在。事件模型必须使用真实时间或明确的25fps派生映射；保留原文件，记录重采样映射，不能简单沿用输入帧序或复制参考模型的fid-1。既有33段曾用于球模型选权重，后续把它们作为事件验证时必须披露这种使用；严格确认集要有未用于本轮选择的来源，不能称所有历史数据都是未见测试。

## 7. 路线比较与建议

| 路线 | 能解决什么 | 主要代价/风险 | 本次决策 |
| --- | --- | --- | --- |
| 继续叠加SG、固定阈值和局部规则 | 局部噪声、特定误报 | 公共15段反复选择；候选覆盖与启发排序的结构问题仍在 | 保留为基线，暂停零散堆叠 |
| 保留检测器，训练轻量时序事件模块 | 缺失上下文、触台与击球区别、事件排序 | 需要事件标签；仅用坐标仍可能信息不足 | **优先验证** |
| 在时序模块加入局部图像/检测特征 | 轨迹相似时利用接触画面和人物/球拍上下文 | 更多标注覆盖与推理开销 | 前一路有明确残留混淆时再验证 |
| 直接换更大的球检测网络 | 上游漏球、定位质量 | 未解决事件任务；可能损失速度分，需重新适配训练 | 保留小规模受控A/B，不作为首要重构 |
| 完整TTNet式联合多任务网络 | 共同学习定位、场景和事件 | 训练数据、时域、标注和部署适配量大 | 借鉴模块设计，不直接整体移植 |
| 单目物理/3D或多机三角化 | 几何与接触物理关系 | 标定、投影和先验适配成本；无同步相机组 | 暂缓；不能把三个角度当同步三机 |

BlurBall作者实现本身是HRNet多帧、模糊感知检测器，代码为MIT并提供权重入口，不能仅凭它没有直接输出触台就认定“底层模型很烂”。[作者仓库](https://github.com/cogsys-tuebingen/blurball)

TTNet原论文将球定位与事件识别联合建模，但输入为120fps的9帧序列，并在其自有数据上评估。9帧首尾跨度在120fps约0.067秒，在本题25fps约0.32秒，不能照搬时间窗口、训练权重或论文分数。本评审只把它当作图像+时序事件分支的设计依据，没有核验到适用于本赛题的可直接部署权重。[原论文](https://arxiv.org/pdf/2004.09927)

TrackNetV3针对羽毛球定位/轨迹修复，代码与预训练权重公开为MIT；它提供上游漏球修复的参考，任务和运动规律与乒乓球触台不同，本轮未下载或验证。[作者仓库](https://github.com/qaz812345/TrackNetV3)

## 8. 一次有边界的下一轮实验

完整设计保存为analysis/next_experiment_protocol.json，以下是实际执行顺序：

1. 核实训练视频来源，冻结事件训练、开发、确认划分；给一批覆盖三角度、遮挡和击球的完整视频补事件标注并复核帧对齐。没有可靠事件验证前，不启动大规模结构搜索。
2. 冻结当前A0；A1采用小型时序卷积，输入归一化球位置、真实时间、检测置信度、缺失mask、运动量及球台相对位置。初始上下文约0.5秒，预先固定设计。逐原始帧产生事件分数，**不要只给旧规则的263个候选重打分**，否则被旧窗口和速度门槛删掉的事件仍无法恢复。
3. A1先比较事件级精度；如果残留错误证明坐标信息不足，再做唯一结构增量A2：局部图像或复用检测器特征。球拍附近真实触台也要保留，手腕距离不作为绝对真值。
4. 在事件模块确定后，对初始球权重/epoch8做固定流程配对。开发阈值、训练权重都只用事件开发集选，最后对确认集和公开集各做一次完整报告。
5. 以完整视频的一对一事件匹配、分角度F1、误报/漏报和总分决定采用。给出按来源组配对的误差不确定性；样本少时承认结论有限。不能以训练loss、逐帧准确率或缓存FPS替代正式指标。

A1/A2的代码尚未实现、尚未训练，本轮没有承诺会提高多少分。若确认集不改善，就保留A0，并按新证据决定补数据、改检测或停止该路线。

## 9. 工程预算与可维护性

当前完整推理59.3fps，平均约16.9ms/帧；50fps预算20ms/帧，按这次测量粗估只剩约3.1ms/帧新增开销。降到45fps会损失约2.45性能分，精度提升须补回这部分才能提高总分。双GPU和大显存不等于可以无限叠模型，最终仍需同环境完整实测。

当前姿态RGB缓存随视频长度线性增长：854×480×3字节/帧，750帧约0.86GiB，仅这一项。公开视频短，不能据此证明长视频内存可控。候选实现应考虑有界上下文或按需二次读取，并重新计时；默认逐帧多候选、姿态诊断输出也要预算<1GB。

部分配置字段与源码硬编码重复，例如独立支持窗口、球台阈值/一致性；当前数值一致，未造成此次对照变化，但未来仅改JSON可能静默无效。新模块应统一有效配置并保存运行时快照，避免无效参数实验。保持球检测、事件判断、输出接口可替换，让架构改变有清晰的对照边界。

## 10. 复现与交付

code/audit_pipeline.py只读取已冻结轨迹、姿态与GT，复现生产后处理并输出阶段审计；code/compare_cached_models.py比较历史球权重缓存；code/inspect_cases.py在CPU解码生成抽帧图。已有输出存在时主审计/模型比较会拒绝覆盖。下次重跑应先复制脚本并使用新的评审目录，不修改本次证据。

原始证据：analysis/provenance.json（输入文件SHA256、15段回放相等）、stage_summary.json、all_gt_opportunities.json、fn_cases.json、fp_cases.json、cached_model_comparison.json、official_integrity.json。审计日志在logs/audit.log；图像在analysis/visual_review/，未作为正式预测或训练标签使用。源码、唯一评审记录、小型数据纳入Git；图像按原忽略规则留服务器并同步本地。

本轮结论的实际限度：来自公开开发集和历史内部记录；球检测机会覆盖不等于独立准确率，GT辅助诊断不等于可实现成绩；尚无新事件模型或独立确认集结果。当前最佳方案、全部权重及原框架均保留，下一步应按以上固定设计验证，而非从本报告直接宣布新架构成功。
'''
    (EXP/'实验记录.md').write_text(report)
    paths=list((EXP/'code').glob('*.py'))
    dump('review_completion.json',dict(completed_at=now,status='review_complete',production_algorithm_changed=False,training=False,new_gpu_inference=False,recommended_next_step='event labels and dense temporal event-module comparison',source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    status=(ROOT/'STATUS.md').read_text();parts=status.splitlines()
    for i,line in enumerate(parts):
        if line.startswith('- 当前任务：'):parts[i]='- 当前任务：架构评审完成，见20261002_architecture_review。冻结缓存可匹配观测91/92→最终72；主要损失在窗口、事件规则与排序，6个窗口损失同时伴有附近漏球。比赛算法未改。'
        if line.startswith('- 下一步：'):parts[i]='- 下一步：核实视频来源并补事件标签，按评审中的固定方案比较当前规则与轻量时序事件模块；保留初始球权重/epoch8配对，避免继续在15段公开集扫参数。'
        if line.startswith('- 最新：'):parts[i]='- 最新：[架构评审与实验设计](experiments/20261002_architecture_review/实验记录.md)，逐阶段诊断、全部错误案例与后续验证方案。\n- 最新算法：[轨迹拟合与按需姿态查询](experiments/20261002_sg_timefit/实验记录.md)，仍为当前显式候选。'
    (ROOT/'STATUS.md').write_text('\n'.join(parts)+'\n')
    print('Architecture review, protocol, evidence notes and STATUS completed')
if __name__=='__main__':main()
