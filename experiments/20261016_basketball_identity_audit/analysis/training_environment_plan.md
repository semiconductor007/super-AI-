# 本机GPU训练与部署验证待办

- 只读检测：RTX4060Laptop，8GB显存，驱动566.24。本轮主推理venv仍ORT CPU1.18.1；不升级替换比赛要求的torch/numpy/ORT/TRT。
- 检测器原件ONNX元数据：YOLO26n，Ultralytics8.4.131，2026-08-28导出，COCO80，960×960，opset13，batch1，end2end=True。ONNX没有训练优化器/原PyTorch checkpoint；官方可下载yolo26n.pt是同架构COCO起点，不先声称和官方ONNX精确同权重。
- 训练隔离：新建本地专用venv，torch2.1.2+cu118/torchvision0.16.2+cu118/numpy1.26.4固定，Ultralytics8.4.131与原导出匹配；推理venv/服务器环境不改。若不兼容先诊断，不升级比赛固定库。
- 检测数据：仅原train，18场fit每15帧、6场cal每30帧；只保留非空GT帧，原尺寸保存。dev9和holdout8不用于训练/选checkpoint。所有框按原GT不重标。
- 下一轮预设：同架构YOLO26n单类player，小规模20epochs，img960、batch4、SGD、seed20261016，按独立6场cal选择best；若8GB显存不足只降batch2/1，不改变数据划分；先训练前验证原预训练权重在相同cal上的检测表现。记录epoch、lr、seed、权重hash、实际版本与时间。
- 训练后固定检测阈值/后处理及A跟踪做公平对照。必须核验ONNX导出动态、end2end输出、classes与原person=0适配；先做PyTorch/ONNX输出数值与检测匹配检查，不能直接替换官方player.onnx。
- ReID方向：GT身份视频局部，未知跨片对应。同一视频内构造正负对/三元组，按比赛隔离；不能把不同视频同编号当同人，也不能盲目把同一比赛跨片同球员标成负对。可先比较作者预训练OSNet/DeepOCSORT外观模型，再决定体育域训练。
- 最终GPU验证：目标4090环境、GPU解码+TRT、含模型准备/端到端时间分别记录，单卡<24GB、任务<7200秒；50FPS是满分线，不能用缓存重放代替。
- 不自行开启付费服务器，不触碰隐藏平台提交5次额度。GPU环境安装/小试与训练正式运行分开计数。

原厂文档：https://docs.ultralytics.com/models/yolo26/ ，https://docs.ultralytics.com/modes/train/ ，https://docs.ultralytics.com/modes/export/ ，https://docs.pytorch.org/get-started/previous-versions/ 。实际以锁定8.4.131源码和导出验收为准。
