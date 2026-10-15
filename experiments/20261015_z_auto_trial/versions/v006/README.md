# 自动z固定融合：保持判断的加速 v006

完整独立源码，显式入口 `participant.z_auto_v001.solution:Solution`，以冻结v005为父版。泛用性、正确率优先，本版只改变无用计算和CPU调度。

先按原Gaussian拟合四角；原quality的四角条件已经拒绝时，停止拟合其余9点。有效参考仍完整提供相同13点。诊断明确记decoded_point_ids/skipped_point_ids，跳算坐标为null（未计算），不能解释为0或有效参考缺点。

正常finish/reset/异常明确唤醒并join线程；解码失败跳过finish时仍有50ms空闲退出兜底。逐帧阶段8 workers、在途16；默认收尾仍8。外层核实CPU quota/affinity及队友任务后，才可设置Z_AUTO_FINISH_WORKERS=16，只在解码及父finish结束后提高至16 workers、在途32。无法核实资源保持8；推理模块不依赖外部实验脚本。

模型、权重、分辨率、归一化、Gaussian拟合及fallback、SIFT/BF/RANSAC、逐帧种子、参考次序、窗口、事件门和融合规则保持。后台任务均在官方finish计时内完成。worker累计秒与重叠生命周期不能相加当完整时间。

本地等价和边界/中断检查通过；完整GPU正确性及速度待测，不承诺50FPS或隐藏收益。外部资产按runtime_assets.json恢复；服务器可用code/hydrate_server.py --workspace /mnt/storage --version v006。大权重不入Git；官方默认和2D采用不自动切换。
