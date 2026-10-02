"""One experiment record and short status, after verified official joint completion."""
import hashlib,json,subprocess
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_contact_geometry'


def main():
    assert (EXP/'logs/full.exit_code.txt').read_text().strip()=='0'
    baseline=EXP/'runs/baseline_control/outputs';candidate=EXP/'runs/full_candidate/outputs'
    scores=[json.loads((baseline/'score.json').read_text()),json.loads((candidate/'pingpang/score.json').read_text())]
    states={task:json.loads((candidate/task/'run_status.json').read_text()) for task in ('pingpang','basketball')}
    for state in states.values():
        assert state['status']=='ok' and state['validation']['n_errors']==0
        assert all(v['status']=='ok' for v in state['videos'])
    config_path=ROOT/'participant/pingpang/participant/configs/table_contact_v2.json'
    config=json.loads(config_path.read_text());config['event_mode']='independent_wrists';config_path.write_text(json.dumps(config,indent=2))
    weights=[]
    for key in ('ball','table','pose'):
        row=config[key];path=ROOT/'participant/pingpang/participant'/row['path'];actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==row['sha256']
        weights.append(dict(name=key,path=str(path.relative_to(ROOT)),sha256=actual,bytes=path.stat().st_size))
    (EXP/'analysis/packaged_weights.json').write_text(json.dumps(weights,indent=2))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for base in (ROOT/'participant/pingpang/participant/table_contact_v2',ROOT/'participant/basketball/participant/table_contact_v2',EXP/'code')
            for p in base.iterdir() if p.is_file()}
    hashes[str(config_path.relative_to(ROOT))]=hashlib.sha256(config_path.read_bytes()).hexdigest()
    (EXP/'analysis/source_hashes.json').write_text(json.dumps(hashes,indent=2))
    paired=json.loads((EXP/'analysis/paired_full_tracks.json').read_text())
    old=json.loads((EXP/'analysis/cached_comparison.json').read_text())
    pose_cached=json.loads((EXP/'runs/cached_wrists/score_accuracy_only.json').read_text())
    check=json.loads((EXP/'analysis/official_original_hash_check.json').read_text());assert not check['changed'] and not check['missing']
    table=['| 同次开机完整推理 | 精度/75 | 速度/25 | 总分/100 | FPS | TP | FP | FN |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,s in zip(('上一轮球台过滤对照','独立轨迹支持＋手腕过滤'),scores):
        m=s['aggregate_event_metrics'];r=s['scores'];table.append(f"| {name} | {r['accuracy_out_of_75']:.4f} | {r['performance_out_of_25']:.1f} | {r['total_out_of_100']:.4f} | {s['performance']['primary_fps']:.1f} | {m['tp']} | {m['fp']} | {m['fn']} |")
    s=scores[1];m=s['aggregate_event_metrics'];perf=s['performance'];gain=s['scores']['total_out_of_100']-scores[0]['scores']['total_out_of_100']
    record=f'''# 触台轨迹独立支持、球拍误报过滤与参赛代码区集成

日期：2026-10-02（Asia/Shanghai），执行者：本轮 Codex。状态：完成；本轮没有训练；候选保留，官方默认入口未切换，尚未正式提交。

## 要解决的问题与实际改动

上一轮球台范围过滤仍有34个误报，部分来自球心单帧抖动，部分视频样例中球就在击球手腕/球拍附近。新增两项结构校验，固定原球检测epoch8、球台epoch4及事件阈值，不做公开集参数网格搜索：

1. 对速度突变候选额外检查前3帧和后3帧的独立轨迹，各自排除接触帧，至少有2个真实检测；仍要求向上速度变化≥2.5、转向≥8°。支持不足保留原判断，防止缺检测直接降低召回。
2. 在时间去重之前，用固定COCO Keypoint R-CNN识别人手腕。只在人员置信≥0.9、手腕和肘部响应均不低于全身正响应中位数的0.5、前臂长度≥8px（854×480图）时启用；球心到手腕距离小于0.5个前臂长度，视为疑似球拍接触而排除。没有可靠姿态时保留候选。只查看候选接触帧，不使用GT、角度、视频ID或结果目录参与推理。

运行代码：participant/pingpang/participant/table_contact_v2/；配置：同层 configs/table_contact_v2.json；权重：同层 weights/table_contact/。篮球内层新增同名别名，只转接原参考Solution，保证官方联合入口的同一个SOLUTION能同时导入两项任务。全部推理依赖位于参赛者代码区，不再从experiments加载算法或权重。记录、分析和自测输出仍统一放本实验目录。

新增模块入口为 participant.table_contact_v2.solution:Solution。config默认候选模式已设置为independent_wrists，TABLE_CONTACT_MODE可显式选择baseline或independent_sides对照。原participant.solution:Solution及所有原官方文件保持原样。

## 模型、数据和公开集使用

- 本轮训练次数0、训练轮次0。球检测和球台模型来自上一轮内部留出集选择，来源及哈希见experiment_plan.json和analysis/packaged_weights.json；复制进正式代码区，原文件保留。
- 新增姿态权重来自[Torchvision 0.16 官方COCO_V1模型](https://docs.pytorch.org/vision/0.16/models/generated/torchvision.models.detection.keypointrcnn_resnet50_fpn.html)，下载地址、完整SHA256、237034793字节及版本见analysis/pose_weight.json。未安装或升级依赖，torch2.1.2、torchvision0.16.2及官方固定环境保持一致。上游COCO与比赛数据是否重叠UNKNOWN。
- 15段公开视频/2109帧/92有效触台点用于错误分析和本轮结构候选选择。因此这些是公开集开发结果，不是未见过的独立测试，不能推断隐藏榜单会同幅提升。没有新建人工触台内部留出集，本轮不声称泛化验证完成。
- 两项结构对照分别在代码/计划中预先指定固定规则；第一项服务器导出计划时因tzdata缺失失败，CPU评估随后仍完成，后用固定UTC+8时间修复计划导出。不能把晚导出的JSON时间当成首次评估前注册的时间。第二项在运行姿态评估前保存pose_experiment_plan.json。

## 检查与完整自测

两任务integrity.py和scripts/check_env.py均通过，双4090正常，记录analysis/preflight.json。构造了无GT的合成检查：真实反弹保留、单帧定位尖峰排除、近手腕排除、远手腕保留、缺姿态回退，logs/structural_checks.log通过。

实际先用官方乒乓球run.py显式运行新模块的baseline模式，再设置SOLUTION和TABLE_CONTACT_MODE，执行原官方run_all.sh /participant/input <本实验新输出目录>。脚本code/run_full.sh保存完整过程；logs/full.exit_code.txt为0。乒乓球15/15、篮球2/2成功，格式均0非法。篮球原模型第一次在新输出目录构建TensorRT引擎，耗时是其准备步骤；未改其算法。联合输出低于1GB限制。

乒乓球候选开始/结束（框架UTC）：{states['pingpang']['started_at']} / {states['pingpang']['finished_at']}；准备{perf['prepare_sec']:.1f}s、推理{perf['infer_sec']:.1f}s、共{perf['total_sec']:.1f}s。推理FPS含解码/算法/写出、不含准备；包括准备的端到端FPS为{perf['end_to_end_fps_including_prepare']:.2f}，两种计时口径速度分均25。

## 结果

以下为公开集本地复算，非官方排行榜；沿用独立评分器frame±1、欧氏距离≤50px、一对一匹配，忽略GT邻域处理仍是本地假设。

{chr(10).join(table)}

同次开机总分提升{gain:.4f}。候选按角度F1：{', '.join(a['angle']+' '+format(a['f1'],'.6f') for a in s['per_angle'])}。

旧轨迹缓存：baseline精度{old['baseline']['accuracy']:.4f}/75 → 独立支持{old['independent_sides']['accuracy']:.4f}/75 → 加手腕{pose_cached['accuracy_out_of_75']:.4f}/75；TP均72，FP34→32→30。缓存不报FPS。

候选本轮完整轨迹再次固定球/台/姿态结果做后处理对照，结果见analysis/paired_full_tracks.json：baseline {paired['baseline']['accuracy']:.4f}/75，独立支持 {paired['independent_sides']['accuracy']:.4f}/75，完整候选 {paired['independent_wrists']['accuracy']:.4f}/75；候选事件逐点重放一致。它用于隔离后处理效果；不同完整GPU运行的微小检测差异不会冒充后处理增益。

## 结果文件与复现

- 最终乒乓球：runs/full_candidate/outputs/pingpang/predictions.jsonl、run_status.json、score.json、diagnostics/。
- 篮球参考：runs/full_candidate/outputs/basketball/predictions.jsonl、run_status.json。
- 上一轮同次开机对照：runs/baseline_control/outputs/；缓存两项结构消融分别runs/cached_independent/、runs/cached_wrists/。
- 原始命令与日志：code/run_full.sh、logs/baseline_full.log、logs/candidate_joint.log。首次启动的SSH客户端120s超时，但后台任务继续；不是推理失败。一次结果收集启动过早遇到退出码文件不存在，待联合完成后重新收集成功。
- 本轮工具层另有一次上传解压命令引号错误，解压未执行，随后按顺序重试；记录生成器复跑遇到README旧标题不存在，改为稳定章节前缀后成功。均不影响推理结果，没有改官方文件。服务器缺tzdata以固定UTC+8处理，未安装包。
- 若复现，先官方环境检查；为输出指定**新目录**，不要再运行会覆盖本次结果的旧命令：

```bash
source /mnt/storage/competition_setup/env.sh
SOLUTION=participant.table_contact_v2.solution:Solution TABLE_CONTACT_MODE=independent_wrists \\
bash /participant/run_all.sh /participant/input /mnt/storage/experiments/<新实验>/runs/<新运行>/outputs
```

克隆GitHub只获得代码与小记录，没有模型和数据。需要原官方工程环境与公开数据，按analysis/packaged_weights.json取得三个权重；仅姿态模型有公开固定下载地址，球队微调球/台权重留在服务器，不能声称git clone后直接可运行。源码哈希见analysis/source_hashes.json。

## 边界、风险和下一步

与原participant.zip逐字节哈希比较：{check['original_files']}个原文件全部未改、无缺失，见analysis/official_original_hash_check.json。两项框架完整性通过。运行代码/配置/权重全在允许的内层目录，官方默认入口未替换，尚未完成平台方式一正式提交。

这轮约以多11秒推理换取更少误报，FPS仍≥50，但速度余量比上一轮小；GPU型号/负载变化时需要重测。手腕过滤对遮挡、小人物有回退，可能漏掉远离手腕的球拍误报，也可能在近手腕真实落点误删，当前公开集没有损失命中不等于隐藏集保证。不要继续对这15段视频扫参数。下一步先建立人工触台标签的内部留出集，特别覆盖近台击球、遮挡和球台定位回退，再评估召回及运行速度；同时按方式一平台要求验证实际候选入口和部署格式。
'''
    (EXP/'实验记录.md').write_text(record,encoding='utf-8')
    status=ROOT/'STATUS.md';text=status.read_text()
    updates={'- 候选：':f'- 候选：BlurBall epoch8＋球台epoch4＋独立轨迹支持/手腕过滤；公开集完整推理本地复算{s["scores"]["accuracy_out_of_75"]:.2f}/75、{s["scores"]["total_out_of_100"]:.2f}/100、{perf["primary_fps"]:.1f}FPS（非官方榜单）。显式入口participant.table_contact_v2.solution:Solution，运行依赖已放内层参赛者目录；默认未切换、未提交。',
             '- 当前任务：':'- 当前任务：本轮优化与两任务官方联合自测完成；记录在experiments/20261002_contact_geometry/实验记录.md。',
             '- 下一步：':'- 下一步：建立人工触台内部留出集，验证近手腕/遮挡/球台定位回退与速度；按平台方式一验证实际候选入口及部署格式，避免继续在15段公开集扫参数。',
             '- 环境：':'- 环境：本轮双4090、CUDA及两任务官方环境/完整性检查正常；新GPU任务前仍需检查。',
             '- 同步：':'- 同步：本轮Git同步范围为代码、配置、实验记录和小型指标；原始结果另打包到本地，大权重和数据留在服务器。远程同步以main提交哈希核验为准。'}
    text='\n'.join(next((replacement for prefix,replacement in updates.items() if line.startswith(prefix)),line) for line in text.split('\n'))
    if '- 最新：[独立轨迹与手腕过滤]' not in text:
        text=text.replace('## 实验入口\n','## 实验入口\n\n- 最新：[独立轨迹与手腕过滤](experiments/20261002_contact_geometry/实验记录.md)，原始结果runs/full_candidate/outputs/；同次开机对照提升与限制见记录。\n',1)
    status.write_text(text)
    agents=ROOT/'AGENTS.md';a=agents.read_text()
    a=a.replace('新增实验模块在内层参赛者代码区或独立实验代码目录中开展。','新增推理模块、其运行配置及权重必须放在各任务内层participant/；experiments/code/只存训练、分析和自测辅助，不应作为最终推理的外部依赖。')
    a=a.replace('只有乒乓球实现的模块不能直接用于篮球。','只有乒乓球实现的模块不能直接用于篮球。table_contact_v2在篮球内层同名包转接原参考Solution，可用相同显式入口跑联合自测。')
    repeated='table_contact_v2在篮球内层同名包转接原参考Solution，可用相同显式入口跑联合自测。'
    while repeated+repeated in a:a=a.replace(repeated+repeated,repeated)
    a=a.replace('本次准备从服务器建立Git历史并推送。','服务器已建立Git历史，后续代码与对应记录按每轮提交推送。')
    agents.write_text(a)
    readme=ROOT/'README.md';r=readme.read_text();start=r.index('## 重现');end=r.index('## Git使用',start)
    r=r[:start]+'''## 重现当前候选

先阅读 experiments/20261002_contact_geometry/实验记录.md。当前显式入口是participant.table_contact_v2.solution:Solution，运行代码位于各任务内层participant/table_contact_v2/；乒乓球配置位于participant/pingpang/participant/configs/table_contact_v2.json，三个权重位于同层weights/table_contact/，来源和SHA256见该实验analysis/packaged_weights.json。篮球同名入口转接原官方参考Solution。

环境和数据就绪后，使用原官方run_all.sh及新输出目录复现，完整命令见实验记录。原官方默认participant.solution:Solution仍保留；当前候选尚未正式提交。

'''+r[end:];readme.write_text(r)
    print('record saved',dict(total=s['scores']['total_out_of_100'],gain=gain,files_unchanged=check['original_files']),flush=True)


if __name__=='__main__':main()
