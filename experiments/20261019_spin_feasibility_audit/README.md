# 预训练旋转输出有限可行性审计

[实验记录与有限验证方案](实验记录.md)。状态：审计完成，验证实验未运行。

当前研发候选仍是 P1＋P3／`6ba55c3`，显式入口 `participant.contact_position_v001.solution:Solution`；此目录没有新推理模块，不替换默认入口。审计分支 `spin-feasibility-audit-20261019`。

预训练旋转可能作为额外运动特征，短窗口及跨击球适配未证实。已有标签只支持已标接触附近的条件分类分析，不支持旋转真值、事件存在性或精确 XY 改善结论。最多一个实验，12 段／96 接触／320 窗口级前向，按记录中的门逐步执行，尚未开始。

离线证据核验：`code/verify_audit_evidence.py`，实际结果 `analysis/audit_evidence.json`；作者固定源码 URL／SHA256 为 `analysis/upstream_sources.json`。模型来源为 KieDani/UpliftingTableTennis，当前权重 SHA256 `fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77`，路径沿用 P3 外置资产清单；不复制权重、视频或原始归档。

复核需要先按原 P3／P1／event_verifier 记录恢复外部资产。完整命令、输入缺口、证据边界及停止条件见实验记录。没有新训练、模型前向、完整推理、FPS 或评分。
