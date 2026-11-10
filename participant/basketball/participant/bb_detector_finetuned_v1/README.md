# 微调球员检测器 D1

入口 `participant.bb_detector_finetuned_v1.solution:Solution`。仅替换检测权重，保留A关联规则和.35/cap12解码。原官方模型、默认入口和旧候选保留。

需要独立权重 `participant/weights/player_basketball_D1.onnx`，来源与SHA见model_card.json。20轮训练使用原train内18场拟合/6场校准、保留80类头，只训练class0；不使用dev/holdout。代码可走原TensorRT帮助函数或ORT CUDA/CPU，缓存按输出目录隔离。

训练/导出、固定9段开发回归和部署验证均记录于experiments/20261016_basketball_identity_audit/实验记录.md；开发成绩不是平台或独立留出成绩。默认不切换。
