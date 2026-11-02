# P1 原生时间索引的有限并行候选

2026-11-02，本地 Windows；任务标识 `stage2_pts_optimization`。这里只优化时间索引内部解码，P1 事件算法不变，不涉及模型训练、重新检测、保护33内容、服务器或比赛提交。

## 结论和当前身份

候选 `versions/pts_v001/participant`，显式入口 `participant.p1_pts_parallel:Solution`。54个阶段1父文件逐字节不变，新增乒乓球时钟子类、入口和篮球原参考转接共3文件；总57文件。父清单SHA `f2159d180ca24231506c68800ad117ed7f7b746f921edee91a29e4b88714413f`，候选清单SHA `74d465cc083efbecc7ac9715468b00592db7c42533bba9cb301ad8b997e19962`。默认入口、官方框架、模型未修改。候选本地对等检查通过，尚未采用为默认或完成GPU端到端验收。

固定121段19,778帧，每次全部实际解码。原版／候选／候选／原版四遍墙钟依次65.825、41.276、42.152、65.868秒；均值65.847与41.714秒，**本地CPU取PTS成本降低约36.65%**。四遍全部PTS与封存原生时间轴逐值一致；两遍候选均121段走并行路径、0回退。完整缓存重放中两臂均接收官方风格`pts=None`，每个process_frame、finish_video、事件历史和最终799条输出完全一致，并复现封存的阶段1 P1输出。真实新模型调用0。

原版进程峰值驻留60.66／59.64MiB，候选64.54／64.98MiB；本批最大的Python PTS列表27,072字节。上述是整个验证子进程（包括导入和资产核验）的本机测量，不能精确归因于解码器的内存增量，也不是通用内存上限或GPU推理峰值。CPU占用和CPU累计秒未测。详见[机器可读结论](pts_result.json)与`runs/pts_verify_v001/`。

## 选择依据和实际改动

原NativeTime在首次缺失PTS时，额外完整解码本视频，并在核完全部PTS和总帧数后才返回首个时间戳。P1此前服务器批次累计该步骤51.2185秒，故本轮先检查这部分。当前core只传`pts=None`，Solution不能直接复用主解码器的PTS；用packet PTS排序代替decoded-frame PTS没有普遍等价保证，因此本轮没有采用。

跨视频预取需要推断实际遍历顺序，RunContext不提供视频列表；runner没有批次关闭回调，错误时也可能不调用finish_video。其收益和生命周期成本不适合在本轮仅做一个小候选的范围内处理。本轮选择单视频同步全解码、FFmpeg AUTO、固定请求2线程，不创建Python工作线程或跨视频队列。

本机PyAV17.1源码`av/codec/context.py`默认SLICE、thread_count=0。PyAV[官方文档](https://pyav.org/docs/stable/cookbook/basics.html#threading)说明FRAME/AUTO可并行解码帧，同时会增加包输入到帧输出的延迟。原流程本就完整解码并drain后才交出PTS，故该延迟不暴露给P1过程。两线程数在运行前固定，没有搜索线程数网格。

子类只覆盖`_index_actual_video`：具有FRAME_THREADS能力时设置2/AUTO，仍按container.decode得到的实际帧取时间戳，不取packet、不排序、不重采样、不按25fps估计。`resolve`全套frame_id、显式PTS一致性、有限性、严格递增检查继承父实现。全部解码完成、总帧数及已有显式PTS对齐后才设置file_pts。

能力或API不支持、开启/解码异常、corrupt标记、帧尺寸或像素格式改变时，先关闭候选container，再从头调用原NativeTime。原流程失败仍原样失败，没有补时间戳、降门槛或将异常变成成功。仅捕获Exception，不吞取消类BaseException。回退原因只在诊断receipt内，不加到比赛预测。容器同步关闭，无后台待汇合任务；prepare、process_frame、finish、P1规则均为原继承方法，reset只换新的时钟实例。

## 已验证和边界

- 全121四遍逐PTS对等；原P1／候选全121缓存逐调用、finish、事件历史、最终输出精确一致，真实新检测0。
- 22项固定定向合同：实际24帧H.264 VFR+B帧、坏文件/缺失文件/总帧数不符，显式与文件PTS混用、非连续帧号、布尔/非有限值；缺失/重复/逆序PTS、尺寸/像素格式变化、corrupt和不支持线程采用受控解码帧替身。这些替身是控制流证据，不冒充对应真实媒体已测。
- 单独取消检查：KeyboardInterrupt直接传播，已开的容器关闭，不启动原路径重试。复用同一Solution跨121次reset和finish无状态串联。
- 两任务官方integrity及新增入口的真实依赖导入通过；篮球入口等同原Solution。Python3.10做导入，实际PyAV执行使用已有Python3.13/PyAV17.1，没有安装升级环境。
- 独立审查提出初版验证没有重核视频字节和父清单关联；随后`asset_seal.json`补齐121视频472,527,416字节逐SHA、父54文件逐SHA、实际57文件精确集合。此项发生在计时和缓存重放结束后，未伪称前置；今后复跑首先执行`pts_asset_seal.py`。

请求2个codec线程、同时最多1个索引container，没有无界预取队列。PTS列表仍O(视频帧数)；codec参考帧与线程缓冲依赖编码和尺寸，未宣称固定内存上限。格式变化/异常可能触发两次尝试，坏输入成本可能增加但原校验保持。

本机索引耗时不能当作GPU整链FPS，不可据此从历史服务器51.2185秒中直接减出收益。缓存模型结果也不证明GPU环境中整体吞吐或实际资源收益。新固定栈服务器两臂、同engine、完整视频吞吐与峰值内存尚待验证；官方GPU解码的帧对应问题仍是独立未通过项。

## 复现和下一步

本机解释器`C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe`，脚本只引用已有event-pilot-deps的PyAV。实际验证命令：

```powershell
python -B code/pts_verify.py --output runs/pts_verify_v001
python -B code/pts_lifecycle_probe.py runs/pts_verify_v001/lifecycle.json
python -B code/pts_asset_seal.py runs/pts_verify_v001/asset_seal.json
python -B code/pts_report.py
```

`pts_verify_v001`已完成并保留，不能覆盖。今后先对新证据文件运行asset_seal，然后另建运行目录执行verify；机器可读结果保存实际命令、代码SHA、开始/结束时间、退出码与每遍日志。这里的`python`须使用上面的固定解释器。完整源码生成和54父文件复制由`code/pts_build.py`可重现，且拒绝覆盖已改父文件。

下一步仅建议父任务在本地其他准备全部结束后安排一次有限服务器对照：同封存121输入、同固定runtime与engine、原P1与AUTO2各一遍，显式CPU解码＋GPU模型；先核同检测/同输出，再记录prepare、engine、完整infer、索引、总墙钟和峰值CPU/显存。两遍仅作初步端到端诊断；若要宣布稳定速度收益，再预定反序复核。当前没有待执行服务器进程，也未生成或启动服务器任务。

主任务后续采用ABBA四臂，最终以统一实验记录为准；以上保留为本子任务交付时的历史提案。
