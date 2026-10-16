"""Record the completed calibration/development phase without claiming the live full run is done."""
import argparse, datetime, json, pathlib

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def append(p,s):
    with p.open('ab') as out: out.write(s.replace('\n','\r\n').encode('utf-8'))

def main(a):
    phase=a.experiment/'analysis/tracklet_link_v1'
    comparison=read(phase/'D1_L2_dev/comparison.json')
    cal=read(phase/'D1_L2_cal/comparison.json')
    assert read(phase/'D1_L2_dev/process.json')['exit_code']==read(phase/'D1_L2_cal/process.json')['exit_code']==0
    stats={}
    for name in ['D1_L2_cal','D1_L2_dev']:
        proof=read(phase/name/'verification.json')
        stats[name]={'frames':proof['decoded_frames'],'tracks':sum(v['tracklets'] for v in proof['videos']),
            'samples':sum(v['samples'] for v in proof['videos']),'links':sum(v['links'] for v in proof['videos']),
            'max_retained_crop_bytes_at_flush':max(v['patch_bytes_at_flush'] for v in proof['videos'])}
    now=datetime.datetime.now().astimezone().isoformat()
    (phase/'phase_summary.json').write_text(json.dumps({'created_at':now,'stats':stats,
        'cal_variants':{k:{'IDF1':v['Identity']['IDF1'],'MOTA':v['CLEAR']['MOTA'],'FN':v['CLEAR']['CLR_FN'],
            'FP':v['CLEAR']['CLR_FP'],'IDSW':v['CLEAR']['IDSW']} for k,v in cal['variants'].items()},
        'dev_variants':{k:{'IDF1':v['Identity']['IDF1'],'MOTA':v['CLEAR']['MOTA'],'FN':v['CLEAR']['CLR_FN'],
            'FP':v['CLEAR']['CLR_FP'],'IDSW':v['CLEAR']['IDSW']} for k,v in comparison['variants'].items()},
        'full_official_CPU_run':'started 16:38:31, not yet terminal at this recording',
        'holdout_used':False,'goal_complete':False},ensure_ascii=False,indent=2),encoding='utf-8')
    marker='## 16:39 稀疏轨迹衔接：训练侧固定后开发回归'
    record=a.experiment/'实验记录.md'; assert marker not in record.read_text(encoding='utf-8')
    text=f'''\n\n{marker}

本轮问题是检测改善后仍会在遮挡和切镜处新建身份。依据已阅读的StrongSORT作者论文/仓库中轨迹衔接思路，自行实现时间有向、双向最佳、余量确认的余弦匹配；未复制其GPL代码或下载其权重，不将本实现称为AFLink。原A关联、检测阈值、输出框、默认入口保持原样。

第一固定pilot：原6场12段9000帧、原A的828轨迹/3934张均匀采样R2特征，cos≥.88、两侧margin≥.06、轨迹长度≥10、间隔1～250帧。16:14:05实际退出0，IDF1 31.95097%→40.53205%，MOTA42.91239%→42.97269%，FN25886/FP16919不变，IDSW742→696，116条链接。可确定纯多数身份的68条边中67同人/1异人，其余48条未作纯标签结论；这是近似成对诊断，最终依据全序列TrackEval。

均匀行索引需预知轨迹总长度，故仅改采样为可在线执行的端点＋内部SplitMix64固定优先级前三张，最多5张128×256 RGB；未调整上述链接阈值。对应原A固定L2 pilot退出0，104条边，IDF1 40.31617%，IDSW699，12段均改善。可确定59同人/1异人，44条不确定；不声称链接零错误。运行时只保留小裁剪及预测行，不保留整段RGB；视频结束flush，遵守原core.types明示延迟上限。

匹配新检测器的原6场连续校准D1_A于16:34:15退出0：9000次实际CPU检测、无缓存前缀。模型SHA680dce07a2477dde3bc741a0c2ef77e043aff0ad773f860f3e0f4a92fec95645，R2 SHA dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02；均为之前完成的各一次20轮训练，本轮训练次数0。D1_L2校准使用同D1缓存＋真实RGB＋实际reset/process_frame/finish_video，于16:36:44退出0，12段IDF1均提高：50.91426%→61.44563%，标准MOTA89.55179%→89.60947%，FN6085/FP1348不变，IDSW537→493。

随后保持运行源/参数固定，只跑一次9段dev回归，16:37:04→16:38:12退出0（缓存检测＋真实RGB，不是完整GPU推理）。8段IDF1改善、1段持平，五场总体均提高；9段IDSW均下降。校准/开发原始A轨迹逐帧完全一致，新输出的框、帧、总行数逐条不变，离线映射与真实生命周期输出完全一致；GT只在全体输出写完后打开，未使用8段留出。

| 9段dev标准TrackEval方案 | IDF1 | 标准MOTA | FN | FP | IDSW |
|---|---:|---:|---:|---:|---:|
| 原官方B0（历史同划分） | 22.86% | 32.41% | 15733 | 19918 | 1302 |
| D1＋固定A | 54.86315% | 85.74642% | 4687 | 2759 | 347 |
| D1＋逐帧R2（上一阶段） | 56.36194% | 85.83056% | 4677 | 2749 | 321 |
| D1＋稀疏轨迹衔接L2 | 64.35115% | 85.80678% | 4687 | 2759 | 314 |

新入口participant.bb_tracklet_link_v1.solution:Solution全部运行依赖在内层participant。实际模型prepare、首40帧两次reset共80次检测通过，重复输出严格一致；750种轨迹长度的采样索引及实际像素对应正确，裁剪/归一化特征逐元素等于原Embedder.extract，第二次finish不重复输出，reset释放旧视频状态。短烟测本身不证明全视频效果，另有上述全帧生命周期校准/开发证据。

本阶段统计：{json.dumps(stats,ensure_ascii=False)}。裁剪字节是flush时保留量，不是进程内存峰值或GPU显存；缓存/RGB耗时不能作完整FPS。候选卡固定记录校准依据，后续验证在实验记录追加，不把卡中尚未测GPU字样改成已证明。

完整命令、开始/结束、真实PID/退出码、输入/代码/模型/预测SHA见analysis/tracklet_link_v1各process/protocol/verification及archive_manifest。原始全量文件在本机basketball_optimization_20261016/tracklet_link和calibration_tracking，不将预测、特征或权重加入Git。起初两个pilot控制台为exec工具输出，未单独持久化原始控制台文件，已在清单如实注明；后续启动器均捕获原始stdout/stderr并归档UTF-8的*_console.txt，原日志SHA保留。

16:38:31已后台启动原run.py完整9段CPU推理并与固定缓存预测逐条核对，父PID37608、实际run.py PID18224（另有Windows入口包装PID）；本次记录时实进程/命令已查验，尚无终态，不能写成完成。日志/退出码目标：tracklet_link/D1_L2_official_dev；源/参数冻结不再随该dev调参。下一步：等完整入口证据通过，再按冻结方案检验8段留出和目标GPU完整FPS/资源；旧D1_A的57～68FPS不能当新L2速度。平台未提交、整体目标仍active，未宣布达标。服务器自上一GPU阶段结束后未重连，本阶段均本地。
'''
    append(record,text)
    status=a.experiment.parent.parent/'STATUS.md'; raw=status.read_bytes(); lines=raw.splitlines(keepends=True)
    index=next(i for i,line in enumerate(lines) if line.startswith('- 篮球继续优化'.encode('utf-8')))
    lines[index]=('- 篮球继续优化（2026-10-16 16:39）：新D1＋稀疏轨迹衔接L2在原6场训练侧固定后，9段dev标准IDF1 64.35%/MOTA85.81%、FN4687/FP2759/IDSW314；对D1_A提高9.49pp IDF1，8段提高/1段持平，框与帧完全保留。完整9段官方CPU入口16:38:31已启动、尚未完成；新L2的GPU FPS/8段留出仍未验证。D1训练和上一GPU_public_v1证据保留，旧D1_A 57.3～68.1FPS不能作新L2速度。个人分支推进、默认未改、平台未提交、整体仍未达标。见[检测、GPU与稀疏衔接记录](experiments/20261016_basketball_identity_audit/实验记录.md)。\r\n').encode('utf-8')
    status.write_bytes(b''.join(lines))
    append(a.root/'progress.md',f'\n\n{now}：训练侧固定稀疏L2，cal IDF1 50.91→61.45，dev54.86→64.35/MOTA85.81，FN/FP不变、IDSW347→314；8改善/1持平。完整官方CPU父37608/run.py18224活跃已核验，尚未终态；留出/GPU新入口待验。证据已归档tracklet_link_v1。\n')
    append(a.root/'findings.md','\n\n稀疏轨迹外观比逐帧硬IoU约束R2更能恢复长间隔身份：cal+10.53pp/dev+9.49pp IDF1。采样必须可在线部署，已用首尾＋固定优先级3内点实现最多5裁剪；全帧框不变。仍有误链接，不能声称每次ID衔接正确。新候选速度与泛化尚未证明。\n')
    append(a.root/'task_plan.md','\n\n2026-10-16 16:39更新：稀疏L2训练侧校准及固定9段开发回归完成（64.35/85.81，未用留出）；完整官方CPU入口正在运行，等终态后冻结独立留出及新GPU测速。原整体目标保持。\n')
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','experiment']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
