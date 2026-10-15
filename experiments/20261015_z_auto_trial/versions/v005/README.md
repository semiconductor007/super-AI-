# 自动z固定融合：流水配准 v005

完整独立源码，显式入口 participant.z_auto_v001.solution:Solution。以冻结v004为父版；算法仍是自动桌点、独立帧配准、固定z窗口及z优先补2D空档。

本版在process_frame逐帧到达过程中，严格按原顺序尝试参考画面；一旦参考确定，将已到达的合法球观测帧提交CPU配准，后续帧继续检测。observed_frame_id=f-1、conf≥0.75、原像素/SIFT/BF/RANSAC/QC/z/融合规则保持。finish_video收齐全部配准结果后才建立窗口、推理和写最终预测。

配置主方案8 workers，在途含排队上限16；未提交部分仅存帧号。CPU worker空闲50ms自动退出，没有永久等待的池；正常finish/reset/异常路径明确cancel/join，解码失败跳过finish时有限任务完成后也可自动结束。worker不调用GPU、不持有Solution引用。后台重叠时间计入官方整段墙钟，不能相加worker耗时或用未完成任务刷FPS。

engine.py保留独立串行调用接口用于固定输入检查；正常Solution使用已完成的流水结果。完整events诊断及performance均保留。registration_sec在本版为从参考建立到配准收齐的生命周期，可能与解码/球检测重叠，不能与其它阶段直接相加；streaming字段另列worker累计、主线程advance及finish等待。

所有原模型与49份官方文件引用父版来源和SHA；runtime_assets.json、provenance.json及source_manifest.json记录。runtime_dependencies.zip同父版，大权重不入Git。code/hydrate_server.py --version v005恢复已有服务器资产并核验，推理运行仅依赖内层participant包。

本地等价检查、真实完整推理结果及失败项见../../实验记录.md。未经完整GPU对照不宣称提速或50FPS，也不自动替换2D采用基线。
