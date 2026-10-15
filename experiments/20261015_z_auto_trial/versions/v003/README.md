# 固定自动z组合 v001

完整独立小源码；默认solution.py仍为官方参考，候选仅在显式入口启用。原父版E03＋E06＋E05仅空档源码保持。新增推理和第三方源码均在pingpang/participant/z_auto_v001/内，运行不导入experiments代码或公开GT。

三臂：

|用途|模块|
|---|---|
|当前自动基线|participant.e05_gap_v001.solution:Solution|
|自动z控制（同时计算2D影子用于诊断，非最省算力的纯z实现）|participant.z_auto_v001.solution:PureSolution|
|固定组合|participant.z_auto_v001.solution:Solution|

内层模块按视频元数据选择固定5参考帧中的首个QC合格帧，自动预测桌点；未知不给z事件。对可用视频统一配准，固定z谷底/高度/XY门，再保护z事件并补2D的10帧空档。没有手工桌点、视频ID或视角路由，不恢复变向例外，不改坐标。输入时间按容器CFR帧率派生，帧号不变；本地1009窗口的支持及最终事件与实际PTS分析结果核对一致。

模型和依赖资产不放Git，具体相对目标路径、SHA在runtime_assets.json：原ball.onnx、原E06 table_epoch4、作者B2桌点、作者ours三维、2.09MB纯Python依赖源码归档。三维/桌点权重来源和许可见provenance.json及vendor/中的许可证。pure-Python归档不含torch/numpy/scipy或原生动态库，不升级基础栈；SciPy/OpenCV等仍使用比赛环境现有版本。

部署应取本实验delivery包（包含新增两个模型和依赖归档），在服务器新实验目录恢复源代码与资产。code/hydrate_server.py仅从原participant.zip恢复4个公开数据小文件，链接既有球/E06权重并核对全部哈希；不会覆盖共享入口。E06原权重仅在服务器历史位置，本地生命周期检查用保存的真实检测器输出/桌框/配准输入，未声称真实GPU prepare通过。

code/run_full.py使用原run.py显式入口依次跑三组，独立输出，共享本批新TRT缓存，防止重复构建。原run.sh固定/participant路径，因此独立副本不直接调用它。只跑乒乓球；篮球仍保留原版，不能将此SOLUTION全局用于run_all.sh。

本地固定缓存精度51.376→58.062/75，77TP/31FP（当前2D为69/38），新增11命中、丢3。是公开开发结果；完整速度、GPU数值、Linux/完整流程未验证。源码/资产闭包和15视频生命周期已做，实际FPS与总分必须等官方完整运行，不能把缓存速度当FPS。

配准按资源配置并行：motion_workers上限16，实际最多逻辑CPU数的一半；SIFT内部1线程，每帧独立种子。z按16窗口批处理。1/4工作线程的固定24图配准输出完全一致；15段1009窗口批处理后的原事件与坐标完全一致。服务器将检查实际资源、完整耗时和精度后再作采用决定；共享默认不切换。

封装修复v002：只补齐yapf_third_party辅助源码；算法/权重/阈值和原框架不变。v001失败日志保留。实际服务器应使用--version v002，复用full_v001已建TRT缓存。此前本地封装检查额外暴露了辅助依赖目录，未能证明完整依赖闭包；本版在服务器只用候选ZIP与现有基础环境复核。

封装修复v003：隔离检查进一步补齐tqdm、tomli和colorama纯Python源码；前两版本保留。算法仍不变。
