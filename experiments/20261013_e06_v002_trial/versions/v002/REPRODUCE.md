# E06 v002 独立原型（未采用）

原官方小代码完整副本；独立新增入口为 `participant.e06_v002.solution:Solution`。
默认官方 `participant.solution:Solution` 保持原样。本版图像几何验收失败，不用于提交或服务器评分。

原包、视频和大权重引用外部资产，不纳入Git。克隆后先用实验 `code/materialize_official_v2.py` 从已锁定的 `participant.zip` 恢复原 public_data 等文件；原 ball.onnx SHA及表epoch4来源见版本 source_manifest.json。若要复现prepare，需要将哈希一致的既有表权重链接到内层weights/e06/table_epoch4.pth，当前本地未加载该权重。

运行模块仅依赖任务内代码和官方既有图像/模型环境；experiments/code仅是分析入口。图像检查可在本地使用隔离依赖，不应升级服务器固定torch/numpy/TRT环境。

完整检查与未通过项见本实验唯一实验记录。开关关闭、不确定区域回退的行为已用真实B0类与缓存核对；GPU prepare、图像输入完整视频测速、公开事件精度与隐藏集均未验证。
