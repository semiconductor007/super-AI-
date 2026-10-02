# BlurBall 实跑结果独立复核

本次通过已有SSH控制socket只读获取服务器 `/mnt/storage/experiments/blurball_20260929/run_robust` 和 `run_official` 的实际输出，未执行任何模型推理。读取了各自的 `score.json`、`run_status.json`、`gpu_samples.csv`、`validation.log`、`process.json` 和逐视频事件诊断，并与本地下载文件SHA-256逐一核对。

所有分数均为**15条公开验证视频上的独立本地复现分**，不是官方隐藏榜单成绩。忽略点处理假设、主FPS口径、未定义区间详见评分器README。

## 结论

固定预训练BlurBall已经完整运行，但本轮落点检测结果低于现有参考实现：主robust模式为 **66.1749/100**，比参考低 **3.8224分**；official-style模式为 **65.6400/100**，比参考低 **4.3573分**。两种BlurBall模式的性能分均已封顶，因此本轮差距来自触台事件精度，不能通过进一步提升FPS弥补当前分差。

这是固定参数、无训练的首轮适配评估，不能把“BlurBall模型成功运行”表述成“已经超过基线”。也不能凭这15条公开片段断言某种模型在所有数据上更好。

## 分数与计时

| 运行 | F1 0度 | F1 45度 | F1 90度 | 精度/75 | 推理FPS | 性能/25 | 总分/100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原参考实现，服务器已有结果 | 0.425532 | 0.666667 | 0.707692 | 44.997272 | 84.9 | 25 | 69.997272 |
| BlurBall + robust，预定主实验 | 0.355556 | 0.615385 | 0.676056 | 41.174913 | 77.0 | 25 | 66.174913 |
| BlurBall + official-style，预定对照 | 0.352941 | 0.595238 | 0.677419 | 40.639966 | 79.3 | 25 | 65.639966 |

| 运行 | TP | FP | FN | 预测总数 | 忽略预测 | prepare秒 | infer秒 | total秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原参考 | 61 | 43 | 31 | 109 | 5 | 192.7 | 24.8 | 217.5 |
| BlurBall robust | 56 | 46 | 36 | 105 | 3 | 1.0 | 27.4 | 28.4 |
| BlurBall official-style | 55 | 50 | 37 | 108 | 3 | 0.9 | 26.6 | 27.5 |

- 主推理FPS直接采用官方框架 `performance.infer_fps`，排除prepare，包含实际解码、预处理、模型、后处理和写出开销。不要用每视频FPS的算术平均替代。
- 两次BlurBall运行的 `timing.total_sec` 为28.4秒和27.5秒，均远低于7200秒；完整外部进程墙钟分别30.1906秒和29.3669秒，亦满足限制。
- 含prepare的端到端FPS分别为74.2606和76.6909，仍超过50，故保守参考总分与主总分相同。
- 参考实现历史结果包含首次TensorRT引擎构建190.4秒，BlurBall本轮没有构建TensorRT引擎。不能把二者total差距简单解释为模型推理快了数倍；原参考历史推理部分实际仍更快。没有重新运行参考模型，保留其历史运行背景。

## 独立匹配与格式复核

将本地下载的原始预测、原始run_status和已核实的公开GT重新送入评分器，重新计算结果的 `scores`、`per_angle` 和 `aggregate_event_metrics` 与服务器输出完全一致；另外由整数TP/FP/FN重新手算三视角加权精度，数值也一致。没有覆盖服务器原始score，没有修改预测。

每视角事件计数：

| 模式 | 视角 | TP | FP | FN |
| --- | --- | ---: | ---: | ---: |
| robust | 0度 | 8 | 16 | 13 |
| robust | 45度 | 24 | 16 | 14 |
| robust | 90度 | 24 | 14 | 9 |
| official-style | 0度 | 9 | 21 | 12 |
| official-style | 45度 | 25 | 21 | 13 |
| official-style | 90度 | 21 | 8 | 12 |

两次运行均为15/15视频成功、2109/2109帧处理完成，无失败、无跳过、无CPU解码fallback。独立官方格式检查均 **0 errors、0 warnings**。robust105条预测，official-style108条预测；文件计数与run_status一致。

## 显存与GPU记录

| 指标 | robust | official-style |
| --- | ---: | ---: |
| PyTorch峰值allocated MiB | 539.2104 | 539.2104 |
| PyTorch峰值reserved MiB | 886 | 960 |
| GPU0外部采样峰值占用 MiB | 1765 | 1839 |
| GPU0外部采样峰值利用率 | 38% | 53% |
| GPU1外部采样峰值占用 MiB | 4 | 4 |
| GPU1外部采样峰值利用率 | 0% | 0% |
| 每张GPU采样条数 | 57 | 56 |

模型按配置使用cuda:0；GPU1基本闲置。外部nvidia-smi采样是设备层数据，包含驱动/上下文及可能的其他进程，并且约0.5秒采样无法保证捕获瞬间峰值；不能与PyTorch分配峰值混为一谈。上述记录未显示显存容量瓶颈。

## 保护文件与默认方案

通过SSH执行官方 `python3 /participant/pingpang/integrity.py --verify`，返回码 **0**，输出“完整性校验通过”。受保护清单为14项；服务器 `.integrity.json` 内容与最初下载的副本完全一致。未通过重写完整性基准绕过检查。

为避免本轮试验让当前默认方案退化，主代理保留实测BlurBall为可独立选择的 `participant/blurball_solution.py`，并恢复默认 `participant/solution.py` 为原参考实现。独立只读SHA核对已确认：

- 当前默认 `solution.py` 与初次下载的原参考文件完全相同。
- 当前 `blurball_solution.py` 与本地审查过并用于本轮实跑的BlurBall代码完全相同。
- 后续复现BlurBall应显式使用 `--solution participant.blurball_solution:Solution`，并保留两种后处理的配置；这只改变模块选择路径，没有改动已经实测的算法内容。

保存证据：`active_solution_check.json`、`runtime_review_sources.json`、`results_checks.json` 与 `comparison.csv`。

## 报告中的剩余限制

- 团队GitHub仓库仍未取得可读内容，本轮不应声称已审阅或更新该仓库。具体网页/API/git状态记录在 `repository_access_check.json`。
- 原微信临时赛题MD已失效，本次规则来源是此前会话中的已读摘录与现存官方工程交叉核对，不应写本次重新读到原文件。
- 现有数据审计发现一段视频容器FPS元数据约25.0015，与25略有差异，但所有视频解码帧数都与manifest一致。区分元数据严格比较失败和实际帧漂移。
- 本轮未训练触台模型；更适合将剩余工作指向有独立训练/验证划分的触台识别、球台约束和轨迹错误分析。不能在这15条数据上反复搜索阈值后把最高分称为独立测试分。
