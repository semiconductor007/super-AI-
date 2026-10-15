# 画面输出门控候选

入口：`participant.bb_scene_gate_v1.solution:Solution`。继承短失联续接A；所有帧继续更新检测和跟踪，仅在返回结果时按图像分类分数过滤整帧。低分连续3帧开始屏蔽，分数恢复立即放行。跨视频reset清空门控状态。GT、比赛名、帧号、缓存和实验目录均不是推理依赖。

需要原`weights/player.onnx`及新增`weights/scene_gate_v1.npz`，都位于篮球内层participant下。权重不入Git；本轮门控文件来源、SHA及本地路径见model_card.json。复制后核对SHA，或按实验记录从原训练数据重建，不要直接用随机生成的权重替代。运行额外只用已有NumPy/OpenCV，不需要sklearn；后者仅用于训练辅助脚本。

此模型学习“应有GT输出”的弱标签，不等同于精确识别回放。9段dev上减少3853个空GT误输出，但正常画面误关导致新增210个人次漏检；马刺vs勇士的单场IDF1略降。保留作候选，不切换官方默认入口，未验证内部留出或GPU完整速度。

代码和详细复现：仓库`experiments/20261015_basketball_scene_gate/实验记录.md`。训练、校准和开发评价分场次，dev没有用于选阈值。
