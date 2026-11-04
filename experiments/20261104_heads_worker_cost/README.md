# 双头执行开销对照

完整范围、失败准备、源码与权重身份、实际结果见[实验记录](实验记录.md)。候选显式入口为 `participant.heads_worker_joint:Solution`；保持原算法、权重、原生时间和输出释放顺序，仅将两头放入独立CPU进程。官方默认入口未替换。

Git不包含视频、TensorRT缓存及权重。复现需恢复上一轮 `20261103_heads_runtime_and_3d` 的完整公开运行包（ZIP SHA256 `23b77053050d609f327ae239a0a66ebd97013416068bc1fd7e6a1adc7d4773b0`），以及记录中指定的固定环境与GPU引擎。两个头的权重manifest SHA256为 `f64b3b6baa9fbb1631d74976040d5ab6bb1e167a98757d189079f2c1d6faac15`；每项资产以runtime manifest关联。源码克隆本身不可直接完成推理。

`code/build_worker_runtime.py` 从完整父运行版本复制73项不变资产并添加5项源码。`code/worker_cost_batch.py` 默认仅检查计划，执行须显式 `--execute`，始终使用新输出目录。既有服务器部署缺失规则快照的恢复副本和最终 `packet_v003` 路径见实验记录；旧失败目录保留，不复用其结果。
