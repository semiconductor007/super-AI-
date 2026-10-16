# D1检测与R2外观的固定组合

入口 `participant.bb_detector_reid_v1.solution:Solution`。依赖同层bb_detector_finetuned_v1、bb_reid_finetuned_v1的模型卡和两份独立权重；A/R1关联、输出和跨视频重置不变。数据只用于离线评价，不读取GT参与推理。

本组合需要独立对照决定是否值得增加外观计算；单个组件的成绩不能当组合成绩。完整过程在experiments/20261016_basketball_identity_audit/实验记录.md，默认不替换。
