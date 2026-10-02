# 训练选择与恢复独立审查

审查范围为 `training/train.py` 的epoch导出、best权重选择、完整state提交和resume流程。评估代理未修改训练源码，发现问题后已由训练代理修复，并由主代理通过CPU测试验收。

## 已发现且修复的问题

1. **best别名与已提交state可能错配。** 原实现先改写best权重，再保存本epoch完整state。若中断于两者之间，或选择较早state恢复，磁盘best可能来自较新epoch，而内存best选择元数据来自旧state。后续没有再提升时，错误对应关系会一直留在audit与评估中。新增 `restore_best_exports` 根据已提交state里记录的selected epoch，从 `epoch_XXX.pth`（epoch0则取 `pretrained_evaluated.pth`）校验epoch及验证标量，先验证两个来源都正确，再原子恢复best别名。
2. **最后epoch恢复时audit可能永远滞后。** 如果最后epoch state已提交，但日志/audit尚未发布，resume后的start_epoch大于最大epoch，训练循环不会再次执行。原代码会正常结束而保留旧audit。现在新增 `publish_audit`，在resume重建历史后立即调用，不依赖必须再训练新epoch，重新发布audit、权重hash、sidecar和latest_state。

重读修订代码后，确认两项修复均已接入resume实际路径；它们不改变损失函数、选择指标、阈值或训练算法。

## 选择与导出核对

- `best_trained`只在epoch>=1的训练循环内建立，epoch0只参与 `best_overall`。
- 选择以内部留出集hit_rate_10px_at1080p最大为主、验证masked sigmoid-MSE较低为次。严格大于才替换，完全相同保留更早epoch。
- best_trained与best_overall分别维护；原始权重可能保持best_overall，但不会冒充训练后best_trained。
- 每epoch导出轻量权重，再保存完整恢复state；恢复state包含模型、优化器、AMP scaler、随机状态、已提交历史及选择元数据。
- 推理导出只有model_state_dict及标量，兼容既有weights_only=True加载。训练恢复state包含NumPy/Python随机状态，不应该作为推理权重或来自不可信来源。
- 本评估模块进一步核对best_trained sidecar SHA、selected_epoch>=1及权重内部epoch一致，能在正式评分前阻止元数据错配。

本审查不宣称跨设备或软件版本的逐位确定性恢复。数据缓存、依赖和训练设置保持固定，仍应保留配置、split/cache manifest及文件hash证据。
