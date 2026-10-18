"""Archive small first-round E08 evidence and its explicit stop decision."""
import argparse,datetime,hashlib,json,pathlib,shutil,subprocess


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main(a):
    evidence=a.experiment/'analysis/probe_v1';evidence.mkdir(exist_ok=False)
    state=read(a.root/'runs/capture_v1/process.json');mapping=read(a.root/'runs/mapping_v1/mapping_and_coverage.json')
    fusion=read(a.root/'runs/fusion_mean_v1/summary.json');interior=read(a.root/'runs/fusion_mean_v1/interior_check.json')
    assert state['exit_code']==0 and state['status']=='completed' and state['videos_completed']==6
    assert mapping['mapping_supported'] and mapping['complementarity_passes_predeclared_10_frames_3_sources']
    assert fusion['summary']['.75']['gained_frames']==10 and fusion['summary']['.75']['lost_frames']==25
    assert interior['aggregate']['gain']==5 and interior['aggregate']['loss']==25
    sources=[*sorted((a.root/'runs/capture_v1').glob('*.json')),
        *sorted((a.root/'runs/capture_v1').glob('*/capture_receipt.json')),
        a.root/'runs/mapping_v1/mapping_and_coverage.json',a.root/'runs/mapping_v1/per_source_mapping.json',
        *sorted((a.root/'runs/fusion_mean_v1').glob('*.json')),a.root/'review_v1/examples.json']
    sources=[p for p in sources if not p.name.endswith('_predictions.json')]
    entries=[]
    for p in sources:
        target=evidence/p.relative_to(a.root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        entries.append({'source':str(p),'archived':str(target.relative_to(evidence)),'sha256':sha(p),'bytes':p.stat().st_size})
    model_assets=[]
    for p in sorted((a.root/'runs/capture_v1').glob('*/heatmaps.npy')):
        receipt=read(p.parent/'capture_receipt.json');assert sha(p)==receipt['raw_heat_sha256']
        model_assets.append({'path':str(p),'bytes':p.stat().st_size,'sha256':receipt['raw_heat_sha256']})
    save(evidence/'archive_manifest.json',entries);save(evidence/'raw_heat_locations.json',model_assets)
    record='''# E08 三时间通道复用：首轮实际执行与停止结论

## 结论

**本轮等权热图融合原型：不采用。** 真实三时间通道映射和互补信息均已获得证据，但固定均值融合会压低真球峰值，训练侧逐帧覆盖退步，触发E08任务书停止条件。没有因此继续扫权重/阈值，也没有申请服务器完整跑分；不能将这个结果概括为所有E08方案都无效。

用户于2026-10-18明确授权“开始跑E08”，并答复旧研发58340仍在排队或关机。本轮全在Windows本机执行，不SSH探测、不操作电源、不使用提交实例58299、不修改队长共享/default或任何官方框架。个人分支e08-threechannels-20261018，指定共同基线ef148397bb4aa445f49b1ff1269a0bf7a0c3529a，文档3777b76；认领只改个人分支表中E08一行，不替他人认领、不向其他任务发消息。准备/预注册已提交7edd043并推送核对远程。

## 数据、真实采集与通道帧映射

在读模型输出前，固定官方训练包来源目录00/04/08/12/16/20，各选编号最小的完整片段，共6段1547帧。输入原包、六视频/标注字节SHA见analysis/input_manifest.json。源目录不等于独立赛事；只称训练侧诊断。首帧人工看图覆盖高位端线、侧面/斜侧、单双打，没有官方角度字段，不发明0/45/90度标签。视频实际fps约25/30/24.71/23.89/59.86；本次按原帧序列和原球框核查，不重采样、不当head训练25Hz网格。

官方ball.onnx从原participant.zip恢复，SHA a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543，ONNXopset17、输入N×9×288×512、输出N×3×288×512。只读原BallDetector，原resize/归一化/两blank预填/.7阈值/所有过阈像素加权质心不改。ORT1.18.1 CPUExecutionProvider、4线程，实际forward共1547次；逐帧保存全部三个原float32热图、PTS和输入窗口。采集中不解析球标注，ch1解码坐标/置信与原detect逐元素精确相同，6段PTS严格递增。

采集父PID72300，2026-10-18T23:44:43.121046+08:00→23:50:43.719681，真实退出0。6份capture_receipt包含模型前向计时与热图SHA，热图本机约2.7GB、不入Git；重新读取SHA核对通过。模型局部耗时和CPU采集墙钟不是比赛完整FPS。

快速运动球框（相邻帧位移>3热图像素）上，ch0/ch1/ch2的最佳GT偏移分别唯一为-2/-1/0，分母888/890/891，期望偏移的3热图像素命中分别875/881/877。每通道比较固定offset -4至1，不靠源码注释推断。真实帧f的三观测来自end=f+2/ch0、end=f+1/ch1、end=f/ch2，不能直接平均不同时刻的球坐标。

公平主比较沿用父版实际观察范围0..N-2，不给候选新增最后物理帧；有且仅有一个球框的1484个帧参与位置诊断，未标帧不当真负。原阈值.7、3热图像素误差界（1280×720约7.5原图像素）下，ch1覆盖1452，其他通道可救20帧/5来源；只看三上下文都真实的内区间，救15帧/4来源。这个“可任选最好通道”的并集是诊断上界，绝不是使用GT选择预测的算法。球框不是触台位置GT。

## 一个固定原型及其实际结果

预设唯一原型为同真实帧热图的等权算术平均，之后仍用原.7质心、原后级.75置信门槛。首尾仅纳入包含三张真实输入的窗口，不重复尾帧，不把blank当有效上下文；极短片无真实三帧窗则原ch1回退。新增fusion.py在内层participant，推理函数不读GT。所有候选观测先写盘封存SHA，然后才读标注比较；未扫融合权重或公开阈值。

| 逐帧球点诊断口径 | 原ch1命中/1484 | 等权融合命中/1484 | 补回 | 损失 | 净变化 |
|---|---:|---:|---:|---:|---:|
| 解码置信至少.7 | 1452（97.84%） | 1443（97.24%） | 7 | 16 | -9 |
| 后级实际置信至少.75 | 1430（96.36%） | 1415（95.35%） | 10 | 25 | -15 |

.75门槛各来源净变化00:-3、04:+1、08:-6、12:-1、16:-4、20:-2，五来源退步；04唯一+1来自片头。只看三上下文皆真实的1469内区间帧，1420→1400，补5损25，净-20，排除了片头回收造成的乐观错觉。已预测点中位定位误差约.499→.457热图像素，仍不能抵消覆盖损失。

25个损失中：9个均值峰低于.7没有检测，13个仍有检测但低于后级.75，3个位置偏差超过3热图像素。已看四个实际帧及真实热图：04_001/f0为有效未来窗ch0救片头；00_001/f55的峰.808/.773/.606均值降到.653；08_001/f6中ch1 .819均值.731跌破后级门；16_001/f31的ch1 .804均值.623。四图及原帧/热图身份见本机review_v1/gain_loss_review.png、examples.json。例子在结果后选择只作解释，未用于改参数。

## 对齐、依赖与未执行项

当前父版E05 recorder将observed_frame_id标为input_frame_id-1，z/2D/head均使用该契约。全三观测需额外等一帧，直接替换detect会错位；若未来开发部署原型，须统一延迟父process及metadata、末尾flush最后待处理输入，保持N次原前向/原实际帧号，不伪造尾帧。由于本原型在低成本阶段已退步，本轮没有实现这层完整接线，也没有伪造E08 Solution入口。

为保证可追溯，versions/v001/participant保留共同父版134份Git源码的逐字节完整副本和新增纯fusion模块，清单analysis/parent_copy_receipt.json；7项外部模型/离线资产未恢复到该副本，不能称可提交运行包。默认入口仍父版，contact_pair显式入口也未切换成E08。没有完整触台事件回归、公开15段评分、双4090速度或隐藏成绩，训练次数0、服务器连接0。

因此本轮无需为均值原型开卡。E08有互补观测，但何种不压低ch1可靠峰值的门控能够转成事件收益尚未证明；若团队要继续，应另行冻结新原型及训练侧验证范围，不在这六段上连续扫权重后宣称泛化。本轮交回“不采用（当前等权原型）”，原模型与共同contact_pair保持。

## 复现和原始证据

Python：D:/Projects/AI+plan/basketball_baseline_20261015/.venv/Scripts/python.exe，辅助code均在本实验。原数据与大热图在D:/Projects/AI+plan/pp_e08_20261018，Git只保存小型收据/指标/模型源清单。模型和输入SHA、完整采集命令/真实PID/退出码在analysis/probe_v1/runs/capture_v1，其他脚本工具真实退出0但原实现没有独立process收据，未伪造PID或日志。

```powershell
python code/prepare_probe.py --training D:/Projects/AI+plan/pp_train_data.zip --official D:/Projects/AI+plan/participant.zip --output <新的输入目录>
python code/capture_channels.py --manifest <输入>/manifest.json --detector ../20261018_event_selector_integration/versions/v001/participant/pingpang/participant/ball_detector.py --output <新的采集目录>
python code/analyze_channels.py --manifest <输入>/manifest.json --capture <采集> --output <新的映射目录>
python code/evaluate_fusion.py --manifest <输入>/manifest.json --capture <采集> --mapping <映射> --module versions/v001/participant/pingpang/participant/e08_tri_v001/fusion.py --output <新的融合目录>
```

以上路径按从本实验目录运行书写，Python使用已给定环境；输出目录已存在会拒绝覆盖。新prepare的manifest含新绝对路径会改变自身SHA，原视频/模型SHA仍应一致。review_examples.py与archive_probe.py另保存错例及小证据；初次分析的frame_observations.jsonl和候选predictions.json在本地不入Git。捕获控制台原为工具输出，六行进度摘录如需保存须称摘录，不伪称独立原日志。辅助语法检查曾误把Windows不展开的*.py传入py_compile而失败，后改Python glob逐文件通过；未影响或重跑模型采集。
'''
    (a.experiment/'实验记录.md').write_text(record,encoding='utf-8')
    save(evidence/'decision.json',{'at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'decision':'not_adopt_equal_mean_prototype','E08_all_methods_disproved':False,'actual_model_forwards':1547,
        'training_runs':0,'server_connections':0,'mapping_supported':True,'oracle_union_not_deployed':True,
        'downstream_confidence_075_net_hits':-15,'strict_interior_net_hits':-20,'landing_metrics_or_full_GPU_FPS_measured':False,
        'default_or_shared_entry_modified':False,'complete_E08_runtime_entry_implemented':False})
    print(json.dumps({'archived_small_records':len(entries),'raw_heat_files_SHA_verified':len(model_assets),'decision':'not_adopt_equal_mean_prototype'}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','experiment']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
