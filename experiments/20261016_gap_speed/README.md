# gap保持结果提速试验

完整记录见[实验记录.md](实验记录.md)。baseline为队友gap完整源码；v001加四角提前结束与线程唤醒；v002再加精确等价的输入预处理缓冲。三个版本保留完整工程，默认仍官方B0，乒乓球显式入口为`participant.z_gap_v001.solution:Solution`。不要将该入口通过全局SOLUTION传给篮球。

本地验证已完成，GPU完整速度未测。原始权重/视频不入Git，四权重路径/SHA见EXTERNAL_ASSETS.json，输入身份见analysis/input_manifest.json。模型来源继续引用20261015_e05_z_gap_audit及原队友ZIP的来源记录。

Git克隆时需恢复被忽略的runtime_dependencies.zip和公开GT：服务器运行器调用hydrate.py校验并恢复。原官方ZIP须位于/mnt/storage/participant.zip；若代码副本未附纯Python ZIP，原队友7MB包须位于/mnt/storage/experiments/20261015_e05_z_gap_final.zip（来自main，SHA在记录中）。权重按已有服务器路径链接，不下载或修改原件。交付tar已含该纯PythonZIP；它不含视频或权重。

运行先读工作区AGENTS.md、STATUS.md及本实验记录，按费用约定由用户开机。准备的run_server.py为六次完整对照，不训练；CPU检查不得当成正式FPS。旧build_candidate.py/freeze.py保留首次构建用途，目标已存在时主动拒绝覆盖。
