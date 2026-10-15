# A＋镜头运动补偿试验：未采用

独立入口participant.bb_gmc_v1.solution:Solution，只在A卡尔曼预测后补偿镜头的相似变换，其他规则保持；方法与许可证见PROVENANCE.md。使用原官方player.onnx，不额外训练或引入权重。

9段dev一次固定回归退步：相对A IDF1 33.16→32.48%、MOTA42.98→42.61%、FN+50、FP+134、IDSW+20，因此只保留失败证据，不设为默认或组合进当前候选。没有对该dev反复调参数，不能据此否定所有BoT-SORT/ReID方法。

恒等变换6750帧与A逐字节一致，合成平移与XYAH协方差已知答案通过；实际原ONNX正常prepare/reset/process小烟测通过，未测完整检测速度或GPU。完整记录见experiments/20261016_basketball_identity_audit/实验记录.md。
