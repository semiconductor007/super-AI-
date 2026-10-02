"""Persist paired analysis, full-run comparison, hashes and a single handoff record."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,'/participant/pingpang')
sys.path.insert(0,'/mnt/storage/experiments/blurball_20260929/code/scoring')
from score import load_events,score_events,prf
from roi_events import detect_impulses

EXP=Path(__file__).resolve().parents[1]
DATA=Path('/participant/pingpang/public_data')


def main():
    full=EXP/'runs/full_roi/outputs'
    control=EXP/'runs/impulse_control_after_restart/outputs'
    baseline=json.loads((control/'score.json').read_text())
    candidate=json.loads((full/'score.json').read_text())
    status=json.loads((full/'run_status.json').read_text())
    model=json.loads((EXP/'model_provenance.json').read_text())
    history=json.loads((EXP/'training_history.json').read_text())
    selected=next(row for row in history if row['epoch']==model['selected_epoch'])
    videos=json.loads((DATA/'manifest.json').read_text())['videos']
    by_id={v['video_id']:v for v in videos}
    gt=load_events(DATA/'gt_public.jsonl',by_id,ground_truth=True)
    pair=EXP/'analysis/paired_full_tracks'
    pair.mkdir(exist_ok=True)
    records=[];differences=[]
    for v in videos:
        vid=v['video_id']
        raw=[json.loads(line) for line in (full/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        track=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,
                           p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        diagnostic=json.loads((full/'diagnostics'/f'{vid}_events.json').read_text())
        filtered,_=detect_impulses(track,diagnostic['diagnostics']['table_bounds'])
        assert filtered==diagnostic['events'],vid
        events,_=detect_impulses(track)
        records.extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        other=[json.loads(line) for line in (control/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        shifts=[float(np.hypot(p['x']-q['x'],p['y']-q['y'])) for p,q in zip(raw,other) if p['visible'] and q['visible']]
        differences.append(dict(video_id=vid,visibility_changed=sum(p['visible']!=q['visible'] for p,q in zip(raw,other)),
                                mean_shift_px=float(np.mean(shifts)) if shifts else None,
                                max_shift_px=max(shifts) if shifts else None))
    predictions=pair/'unfiltered_predictions.jsonl'
    predictions.write_text(''.join(json.dumps(row)+'\n' for row in records))
    pred=load_events(predictions,by_id)
    rows=[dict(video_id=v['video_id'],angle=v['angle'],**score_events(pred[v['video_id']],gt[v['video_id']])) for v in videos]
    angles=[]
    for angle in ['0度','45度','90度']:
        group=[row for row in rows if row['angle']==angle]
        angles.append(dict(angle=angle,**prf(**{k:sum(row[k] for row in group) for k in ('tp','fp','fn')})))
    paired=dict(scope='Accuracy only: same full ROI ball tracks with bounds disabled',
                per_angle=angles,per_video=rows,accuracy_out_of_75=sum(25*r['f1'] for r in angles),
                filtered_exact_replay_verified=True,track_differences_from_full_control=differences)
    (pair/'score_accuracy_only.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2))
    comparison=[]
    for name,score in [('重启后速度突变对照',baseline),('球台范围过滤候选',candidate)]:
        comparison.append(dict(name=name,**score['aggregate_event_metrics'],
                               accuracy=score['scores']['accuracy_out_of_75'],
                               total=score['scores']['total_out_of_100'],
                               fps=score['performance']['primary_fps'],
                               f1_0=score['per_angle'][0]['f1'],
                               f1_45=score['per_angle'][1]['f1'],f1_90=score['per_angle'][2]['f1']))
    (EXP/'analysis/comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
    with (EXP/'analysis/comparison.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        fields=['name','accuracy','total','fps','tp','fp','fn','f1_0','f1_45','f1_90']
        writer=csv.DictWriter(handle,fields,extrasaction='ignore');writer.writeheader();writer.writerows(comparison)
    hashes={str(p.relative_to(EXP)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (EXP/'code').glob('*') if p.is_file()}
    (EXP/'analysis/source_hashes.json').write_text(json.dumps(hashes,indent=2))
    lines=['| 同次开机完整推理 | 精度/75 | 总分/100 | FPS | TP | FP | FN |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in comparison:
        lines.append(f"| {row['name']} | {row['accuracy']:.4f} | {row['total']:.4f} | {row['fps']:.1f} | {row['tp']} | {row['fp']} | {row['fn']} |")
    record=f'''# 自动球台范围与触台误报过滤

2026-10-02（Asia/Shanghai），执行者：本轮 Codex。状态：完成训练、缓存对照、完整官方框架推理及同次开机对照；候选保留，默认入口未切换，未正式提交。

## 问题与改动

上一实验速度突变候选有许多台外误报。新增独立 SSDLite320 MobileNetV3 球台框定位器，沿用队友 epoch8 球检测器及上一实验全部事件阈值。每段视频取原始帧 0、12、24 定位球台：置信度≥0.5，至少两次框 IoU≥0.5 才启用；取一致框坐标中位数，按1080高扩20px。低置信或不一致时回退到未过滤事件。范围过滤在时间去重之前，因此可同时排除台外错误候选、释放被它压制的真实触台候选。

代码位于本目录 code/；未修改官方框架、默认 solution.py、官方数据或队友原候选。没有针对视频ID、角度或GT写入任何推理规则。该结构方向来自公开集错误分析，应视为公开集开发结果，不能当独立隐藏集成绩。

## 数据、训练与模型

- 原训练数据：/mnt/storage/datasets/pp_train_data；标签是球台框，不是台面角点或直接触台标签。
- 沿用 /mnt/storage/experiments/blurball_training_20260929/train_run/split.json 的源目录分组；03/08/11/15/23 内部留出。
- 训练 {model['train_videos']} 段/{model['train_images']} 张；内部留出 {model['validation_videos']} 段/{model['validation_images']} 张。每视频从有球台标注的帧中等间隔最多取4张，不足4张不重复。
- 02_002 完全缺失球台标注，排除而非当成负样本。见 data_exclusions.json、training_samples.json。
- 上游权重：[PyTorch 官方 COCO SSDLite320](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth)；源码接口：[Torchvision 官方文档](https://docs.pytorch.org/vision/0.16/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)。实际 torchvision 0.16.2+cu118；未安装或升级机器学习依赖。上游COCO是否与比赛视频存在重叠未核实。
- 一次有效球台训练，共12轮；seed 20261002、batch8、AdamW lr0.0003/weight_decay0.0001、输入320、冻结BN统计量、保留91类头，仅球台标签67用于训练。所有参数见 training_config.json。
- 只按内部留出 mean IoU 选 checkpoint：epoch {model['selected_epoch']}，IoU {model['best_mean_iou']:.6f}；该轮 IoU≥0.5 且置信≥0.5的召回 {selected['recall_iou50_conf50']:.6f}。训练和选轮次未使用公开视频/GT。
- 球台权重：weights/table_best.pth；SHA256 {model['sha256']}。源权重和划分哈希见 analysis/input_hashes.json，训练曲线见 training_history.json，来源见 model_provenance.json。权重未上传GitHub。
- 球检测器不再训练：/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/checkpoint_5124f9442498.pth；SHA256 5124f94424987454f2f4b4db9c541542c35bc93c774379e7073de76844752c20。

## 实际运行与复现

服务器UTC记录的有效训练开始2026-10-02 09:51:01、结束09:52:33，即北京时间17:51:01—17:52:33，脚本计时 {model['elapsed_seconds']:.2f}s。三次此前启动均在数据准备阶段失败，没有执行训练更新：train.log跳转末帧失败；train2.log为更新源文件未传完就启动导致旧读取逻辑再次失败（本轮操作顺序错误）；train3.log发现缺失标注。已修正顺序解码、明确排除缺标注、先完成上传再启动。失败日志及退出码全部保留；有效日志 logs/train4.log，退出码0。没有把失败启动算作多次有效训练。

在服务器加载现有环境后执行：

```bash
source /mnt/storage/competition_setup/env.sh
python -u /mnt/storage/experiments/20261002_table_roi/code/train_table.py
python -u /mnt/storage/experiments/20261002_table_roi/code/evaluate_cached.py
bash /mnt/storage/experiments/20261002_table_roi/code/run_full.sh /mnt/storage/experiments/20261002_table_roi/runs/full_roi
bash /mnt/storage/experiments/20261002_event_diagnosis/code/run_full.sh /mnt/storage/experiments/20261002_table_roi/runs/impulse_control_after_restart
python /mnt/storage/experiments/20261002_table_roi/code/build_report.py
```

这些是已执行命令；复现需给评估选新目录，训练应复制到新实验目录，不能覆盖现有模型或运行结果。run_full.sh 内逐项核对两任务完整性及环境，然后显式使用 roi_solution:Solution 运行乒乓球官方 run.py，解码器gpu。启动时双4090可用且无其他任务占用。

## 结果与对照

以下为公开集本地复算，非官方排行榜。匹配frame±1、距离≤50px，忽略GT处理仍是自建评分器假设，见既有评分器说明。公开视频15段、2109帧、92有效触台点。

{chr(10).join(lines)}

候选完整运行开始 {status['started_at']}、结束 {status['finished_at']}；推理 {candidate['performance']['infer_sec']:.1f}s、准备 {candidate['performance']['prepare_sec']:.1f}s、总计 {candidate['performance']['total_sec']:.1f}s。格式结果 {json.dumps(status['validation'],ensure_ascii=False)}，运行退出码0。

候选各角度F1：0° {candidate['per_angle'][0]['f1']:.6f}、45° {candidate['per_angle'][1]['f1']:.6f}、90° {candidate['per_angle'][2]['f1']:.6f}。

缓存旧轨迹对照：上一候选47.1739/75→球台过滤55.0493/75，TP69→72、FP58→33、FN23→20；2段球台定位回退。缓存不提供FPS或总分。完整推理约54.65/75，有小量轨迹/解码差异，不能声称逐点复现。为隔离后处理，另将候选完整推理的同一批轨迹关闭球台范围重放，精度为 {paired['accuracy_out_of_75']:.6f}/75；候选事件重放逐点核验一致，见 analysis/paired_full_tracks/。

重启前FPS约47、重启后完整候选约76，环境吞吐存在变化，不把这部分称作算法加速；采用本次开机的新完整对照评价速度。所有FPS取官方框架记录，包含解码/推理/写出，准备计时单列。

## 文件与交接

- 正式框架输出：runs/full_roi/outputs/predictions.jsonl、run_status.json、score.json；原始日志、开始结束、PID、退出码在runs/full_roi/。
- 同次开机对照：runs/impulse_control_after_restart/。
- 缓存对照：runs/cached_roi/score_accuracy_only.json、table_diagnostics.json。
- 比较表：analysis/comparison.json、comparison.csv；源码哈希：analysis/source_hashes.json。
- 可视化：analysis/roi_overview.png，黄框为扩边后的自动球台范围，绿点为保留候选、红点为删除候选，颜色不是GT对错；没有黄框说明回退。
- GPU设备访问EPERM/NVML错误再次通过用户重启实例恢复；具体触发原因未知。继续执行GPU任务前按AGENTS.md检查。

结论：新增球台范围定位对本公开开发集有效，候选保留供平台方式一下一步验证。默认官方入口保持原样，尚未正式提交。下一步优先处理台内球拍接触/顶点误报、2段定位回退，以及建立有人工触台标签的内部留出验证；不要继续在这15段公开视频反复调阈值后宣称隐藏集提升。球台矩形并非透视台面多边形，仍可能包含球员或台外角落，过滤不是完整的触台判别器。

## 保存时发现的其他改动

旧 experiments/20261002_event_diagnosis/实验记录.md 在工作区已不存在，出现实验记录.md.enc（2026-10-02 09:41:14 UTC）。本次实现脚本未执行该加密/删除；操作者与原因未核实，已询问用户。其他历史目录也有少量.enc文件。本次提交只包含本实验、STATUS及新增输出忽略规则，保留这一未提交删除；旧实验记录仍可从Git历史恢复。
'''
    (EXP/'实验记录.md').write_text(record,encoding='utf-8')
    print(json.dumps(dict(comparison=comparison,paired_accuracy=paired['accuracy_out_of_75']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
