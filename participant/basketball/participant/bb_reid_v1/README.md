# A＋OSNet高分关联候选

显式入口participant.bb_reid_v1.solution:Solution。在A高分第一轮关联中增加作者MSMT17预训练OSNet外观cost，其他生命周期/低分/出生/输出规则不变；不增加GMC或场景门控。无GT、比赛名、帧号分支或experiments运行依赖。

除原weights/player.onnx外，需要weights/osnet_x0_25_msmt17.onnx。权重不进Git，来源/本地路径/SHA见model_card.json，导出脚本和校准记录在experiments/20261016_basketball_identity_audit/。作者OSNet架构、模型和许可来源见PROVENANCE.md。运行只用已有ORT/OpenCV/NumPy，不导入Torch或torchreid。

单次配置固定在新dev预测前：IoU距离≤.5、cosine距离/2≤.25、外观EMA.9，取原cost与外观cost最小值。缺失/零特征回退原A，需要全帧逐字节验证；不得按GT身份或具体比赛设置匹配例外。性能以实验记录为准，作者行人数据集分数不是篮球成绩，未验证留出/目标GPU完整速度前不能定为最终方案。

固定9段dev结果：A→R1的IDF1为33.16%→34.16%，标准MOTA42.98%→42.98%，FN16932→16928、FP13727→13735、IDSW516→511；五场IDF1均略增，保留研究候选，默认未切换。6场训练侧检索Rank1仅50.41%、mAP32.85%，外观区分仍有限。

CPU默认4线程并开启ORT1.18.1的session.set_denormal_as_zero。普通设置与此设置的完整6750帧、51481行预测逐字节一致，SHA5a561c57c91b382e02f774576befda89bc9143cbee50d02ffd5a59e75bde1ec9；原执行源码快照在analysis/reid_v1/evaluated_runtime_source_snapshot.json。该CPU对照不代替GPU数值/速度验证，缓存计时也不包含原检测器。
