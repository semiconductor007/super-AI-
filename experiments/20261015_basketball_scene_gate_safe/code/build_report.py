"""Archive the failed threshold-only experiment and fixed structural confirmation."""
import argparse, hashlib, html, importlib.metadata, json, pathlib, shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x): return f'{100*x:.2f}%'
def main(a):
    root=a.root; run=root/'runs/G3_structure_confirm'; trained=root/'trained/structure_confirm_fixed'; cross=root/'calibrated/crossfit6_zero_close'; view=root/'review'
    assert read(run/'process.json')['exit_code']==0 and read(root/'runtime_smoke/verification.json')['exit_code']==0
    result=read(run/'comparison.json')['variants']; report=read(run/'gate_report.json'); training=read(trained/'training_report.json'); crossreport=read(cross/'calibration_report.json')
    old=read(a.previous/'comparison.json')['variants']; videos=read(view/'verification.json'); shots=read(view/'screenshots.json')
    assert len(videos)==9 and sum(v['frames'] for v in videos)==6750 and all(v['codec']=='h264' and v['fps']==25 for v in videos)
    variants=[('官方原版B0',old['B0']['combined']),('完整ByteTrack C1',old['C1']['combined']),('无门控A',result['A']['combined']),('原门控G1',result['G1']['combined']),('结构确认G3',result['G3']['combined'])]
    headers=['方案','IDF1','标准MOTA','漏检FN','误检FP','ID切换','空GT预测框']; table=[]
    for name,x in variants:
        c=x['CLEAR']; table.append([name,pct(x['Identity']['IDF1']),pct(c['MOTA']),str(c['CLR_FN']),str(c['CLR_FP']),str(c['IDSW']),str(x.get('empty_GT_predictions',x.get('predictions_on_empty_gt_frames')))])
    lines=['# 篮球门控误关修复：分组校准与结构确认','',
        '开始2026-10-15 23:49，训练及评测跨至2026-10-16，Asia/Shanghai。本地CPU，个人分支basketball-bytetrack-20261015，基准baca51813fef329e05940b5caed2293c4ceec91f。执行者本Codex聊天/root。','',
        '结论：保留G3为更保守的开发候选。相对无门控A，没有新增漏检，减少890个空GT误输出；相对G1恢复210个被误删的正确匹配，但放回2976个标准FP，总IDF1/MOTA低于G1。不是各项指标全面超过G1，也不是隐藏集或平台收益证明。默认官方入口未切换。','',
        '| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*6)+'|',*['| '+' | '.join(row)+' |' for row in table],'',
        '## 阶段一：只降低阈值失败，G2未采用','',
        '原18拟合场次按SHA256(safe_gate_fold_20261015|比赛名)排序，连续3场一组共6折。每折只拟合另外15场，预测被排除3场的全部4500帧；原6场校准数据由原18场最终RF预测。共24场36000帧，每一帧的模型都未用过其比赛。RF超参、每5帧拟合抽样、种子20261015完全沿用G1。','',
        '补齐原拟合侧27000帧，原校准9000全帧特征复用；14400个旧样本逐字节一致，不重抽数据划分。用有无官方GT作弱标签，不修改原注释。原3段冲突隔离不变。','',
        f'G1规则在离场分数上误关{crossreport["G1_policy_on_out_of_fit_scores"]["closed_positive_frames"]}个正帧、屏蔽3558个空帧。只降阈值，要求训练侧离场全帧零误关时，最大合格阈值为0，空帧也不再过滤。G2逻辑上退化为A；没有额外重跑dev，不伪造独立G2成绩。该失败说明原RF的跨比赛分数不足以靠统一低阈值实现此零误关目标，并不证明所有门控方法无效。','',
        '## 阶段二：增加灰度结构确认器G3','',
        '阶段一失败之后、看本轮新dev结果之前，固定新的单项方法和参数：颜色RF保持原样，增加灰度结构线性SVM；只有两者同时投关闭票连续3帧才屏蔽，任一不再同意就立即放行。A仍每帧正常检测/更新轨迹，只过滤返回的结果。不是暂停跟踪。','',
        '444维结构特征从同一RGB16×9缩略图计算灰度，用每张图自己的均值/标准差归一化并截断[-4,4]，拼接灰度144维、横向差分144维、纵向差分144维、原12格边缘密度。无HSV、原始RGB颜色输入；仍可能依赖画面布局/HUD，不能称对场馆完全不变。','',
        'LinearSVC1.3.2，C=.01、class_weight=balanced、dual=False、max_iter10000、seed20261015。最终一个模型用原18场5400抽样拟合；另6个临时结构模型和RF使用相同分组，预测其未见比赛。与原6校准场一起，只用训练侧36000帧离场预测选结构阈值。','',
        '固定网格.01上满足共识门控零正帧误关的最大阈值为-2.23（margin是判别分数，不是概率）。阈值+.01会出现训练侧误关，作为最大性检查。原RF门槛.52和连续3帧规则不改。结构确认在训练侧屏蔽530/4128个空帧，无正帧误关；这种保守性明显牺牲过滤能力。','',
        f'结构模型导出NumPy线性系数，与sklearn在全部14400个旧样本上的margin最大差{training["portable_max_abs_margin_difference"]}；推理不导入sklearn/joblib。新增最终权重仅{(trained/"scene_confirm_v1.npz").stat().st_size} bytes，SHA256 {training["model_sha256"]}，内层participant/weights/scene_confirm_v1.npz。另需原G1权重scene_gate_v1.npz，SHA241a2a2ec0afa09da1ef7ec36333375c58509848471b71ba647b8675f76952ab，以及原player.onnx。','',
        '## 开发回归与代价','',
        '固定G3后只对同一9段/5场dev回归一次，6750帧。该dev此前已多轮用于开发，本轮用于定位问题和回归，不能称独立验证；它没有用于本轮拟合或选阈值。8段内部留出完全不访问，GPU/付费服务器/平台均未使用。','',
        f'G3屏蔽{report["closed_empty_frames"]}/836个空GT帧，误关{report["closed_positive_frames"]}/5914个有GT帧。相对A减少890个标准FP，全部来自空GT；FN/TP/IDSW/Identity IDTP均与A相同。IDF1 33.16%→33.44%、标准MOTA42.98%→44.61%，主要来自减少输出，不代表身份关联能力变强。空GT框减少21.73%。','',
        '相对G1，210个被误删的正确匹配恢复，正常帧的13个原A标准FP也放回；空GT误输出从242回升到3205。合计FP+2976，IDF1 34.30%→33.44%、标准MOTA49.67%→44.61%。G1/G3各有取舍，G3只解决本轮开发样例的误关，不保证新比赛零误关。','',
        '| 比赛 | A IDF1 | G1 IDF1 | G3 IDF1 | G3相对A FN | G3相对A FP |','|---|---:|---:|---:|---:|---:|']
    for game,x in result['G3']['games'].items():
        b=result['A']['games'][game]; g=result['G1']['games'][game]
        lines.append(f'| {game} | {pct(b["Identity"]["IDF1"])} | {pct(g["Identity"]["IDF1"])} | {pct(x["Identity"]["IDF1"])} | {x["CLEAR"]["CLR_FN"]-b["CLEAR"]["CLR_FN"]:+d} | {x["CLEAR"]["CLR_FP"]-b["CLEAR"]["CLR_FP"]:+d} |')
    lines.extend(['','## 验证与运行次数','',
        '- A及G1重建输出与既有预测各自逐字节一致，指标逐项一致。G3输出只在A与G1之间放行，不改变框、ID或轨迹状态。',
        '- 3版本每段完整750帧，官方格式0错误/0警告；精确CLEAR匹配逐项等于锁定TrackEval。官方完整性前后通过，正式运行期间冻结资产哈希不变。随后只给烟测辅助增加共识边界断言，未更改门控或模型。',
        '- 烟测正常prepare/reset/process实际调用原ONNX第一帧，ORT4线程设置沿用缓存；检测、G3返回与既有缓存重放完全一致、reset相同。关闭3帧/两模型否决/阈值相等的已知答案通过，运行不导入sklearn。',
        '- 标准TrackEval IoU.5、全帧、无ignore，commit12c8791b303e0a0b50f753af204249e622d0281a；不是官方分数。',
        '- 本轮共13次CPU分类器拟合：6临时RF＋6临时结构SVM＋1最终结构SVM；原最终RF复用，球员检测器训练0。无epoch/学习率，C和seed如上，唯一最终结构模型无checkpoint择优。保存临时模型只供复现，不部署。',
        '- 正式完整9段缓存跟踪＋门控1次，同时重建A和G1；完整整集检测推理0，真实ONNX小烟测1次，视频取证另计。',
        f'- RGB解码+缓存跟踪/门控耗时{report["RGB_decode_and_cached_A_gate_sec"]:.2f}秒，其中process共{report["cached_A_plus_gate_process_sec_NOT_detector_speed"]:.2f}秒，排除了检测；不能当完整推理FPS。GPU/TRT/最终评分未验证。',
        '- 未发生正式模型运行失败；一个辅助patch因行匹配失败被工具原子拒绝，修正后应用，未影响旧实验。两阶段分别保存协议与过程；阶段二是根据阶段一训练结果改变方向，不宣称整轮从一开始全部预注册。',
        '- 下一步可冻结G3作为保守候选与A、G1做一次预先约定的留出对照，再核验完整速度；本轮没有执行。不要继续围绕同9段dev扫参数。','',
        '原始路径、模型/数据/源码哈希、完整运行命令、PID和起止时间见analysis/asset_locations.json及各阶段process.json；数据、模型和视频不进Git。服务器未同步。'])
    (root/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    opts=''.join(f'<option value="review/{pathlib.Path(v["path"]).name}">{i}. {html.escape(v["video_id"])}</option>' for i,v in enumerate(videos,1))
    tablehtml='<tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in row)+'</tr>' for row in table)
    captions={'restored_GT_nonempty':'恢复G1误删的正常画面','returned_empty_GT_outputs':'代价：空GT误输出放回','still_closed_GT_empty':'仍然屏蔽空GT画面','G3_false_close':'G3误关'}
    index={v['video_id']:i for i,v in enumerate(videos)}; samples=[]
    for s in sorted(shots,key=lambda x: (not any(c['category']=='restored_GT_nonempty' for c in x['cases']),x['video_id'],x['frame_id'])):
        label=s['video_id']+' / 第'+str(s['frame_id'])+'帧：'+'；'.join(captions[c['category']] for c in s['cases'])
        samples.append(f'<figure><a href="review/{pathlib.Path(s["path"]).name}"><img src="review/{pathlib.Path(s["path"]).name}" loading="lazy" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)} <button class="seek" data-index="{index[s["video_id"]]}" data-frame="{s["frame_id"]}">定位视频</button></figcaption></figure>')
    # Preserve established viewer controls from G1; replace only report text/media.
    page=(a.prior_root/'查看门控对照.html').read_text(encoding='utf-8')
    head=page[:page.index('<h1>')]; script=page[page.index('<script>'):]
    body='''<h1>门控误关修复与过滤代价</h1><p>9段 / 5场开发回归。G3恢复G1误删的210个人次；相对A不增加漏检，少890个误报。空GT误输出减少21.7%，过滤力度低于G1的94.1%。</p><div class="scroll"><table>TABLE</table></div><p>左上GT，右上无门控A，左下原G1，右下结构确认G3。GT的ID独立，三种预测沿用相同ID。参数只由训练侧交叉检查确定；留出集未使用，标准指标不是平台分数。</p><select id="clips" aria-label="选择对照视频">OPTIONS</select><button id="prev">前一段</button><button id="next">后一段</button><video id="video" controls preload="metadata" src="review/comparison_01.mp4"></video><div><button id="back">后退1帧</button><button id="forward">前进1帧</button><button data-rate="0.25">0.25倍</button><button data-rate="0.5">0.5倍</button><button data-rate="1">1倍</button><span id="frame"></span></div><p><a href="实验结果.md">完整结果、G2失败与计分边界</a>。样例按每段每类首次出现选取。</p><h2>恢复的球员与重新放回的误报</h2>SAMPLES'''
    (root/'查看误关修复.html').write_text(head.replace('篮球画面门控对照','篮球误关修复对照')+body.replace('TABLE',tablehtml).replace('OPTIONS',opts).replace('SAMPLES',''.join(samples))+script,encoding='utf-8')
    archive=a.archive; archive.mkdir(parents=True,exist_ok=True); assert not any(archive.iterdir())
    files=[]
    groups=[('prepare',root/'prepared_full_train',['process.json','verification.json']),('RF_crossfit',cross,['process.json','fold_progress.json','calibration_report.json','gate_policy.json','frozen_inputs.json']),
        ('structure',trained,['process.json','training_report.json','structural_policy.json','frozen_inputs.json']),('dev',run,['process.json','protocol.json','verification.json','comparison.json','gate_report.json','integrity_before.txt','integrity_after.txt']),
        ('render',view,['verification.json','screenshots.json','review_examples.json']),('smoke',root/'runtime_smoke',['verification.json'])]
    for prefix,directory,names in groups:
        for name in names:
            p=directory/name; shutil.copyfile(p,archive/f'{prefix}_{name}'); files.append(p)
    for p in root.glob('*.log'): shutil.copyfile(p,archive/(p.stem+'_console.txt'))
    assets=[*files,root/'prepared_full_train/features.npz',root/'prepared_full_train/rows.jsonl',cross/'out_of_fit_scores.npz',trained/'scene_confirm_v1.npz',trained/'out_of_fit_margins.npz',
        *cross.glob('*.joblib'),*trained.glob('*.joblib'),*run.glob('*predictions.jsonl'),run/'gate_decisions.jsonl',*[pathlib.Path(v['path']) for v in videos]]
    save(archive/'asset_locations.json',[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in assets])
    save(archive/'environment.json',{n:importlib.metadata.version(n) for n in ['numpy','scipy','onnxruntime','opencv-python','av','scikit-learn','joblib','threadpoolctl']})
    print(root/'查看误关修复.html')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['root','previous','prior-root','archive']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
