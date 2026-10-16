# 篮球域外观候选

显式入口`participant.bb_reid_finetuned_v1.solution:Solution`。关联、生命周期、低分续接、出生和输出继承R1/A，增加独立训练权重入口，不依赖experiments。共享代码/许可与作者初始化来源见邻接bb_reid_v1。

仅在固定20轮训练完成、被选权重ONNX数值/校准验证后，使用实验辅助package_trained_reid.py填写实际model_card和部署新权重。准备阶段入口明确拒绝运行；不回退到作者模型造成权重混用。部署权重位于内层weights/osnet_x0_25_basketball_v1.onnx，原作者权重/官方player.onnx分别保留。

训练侧检索不能代替MOT或完整速度。实际采用以实验记录和完成的独立验证为准。

固定20轮已完成并选择第18轮，ONNX SHA`dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02`。9段dev与A同检测/同关联：IDF1 33.16%→34.82%，MOTA42.98%→43.03%，FN16932→16923、FP13727→13721、IDSW516→505；相对作者外观R1仅再增约.66个IDF1百分点，仍为研究候选。模型卡中权重已独立打包，正常原检测器+新外观首帧/reset与缓存预测一致；完整GPU速度和留出未验证。没有切换默认。
