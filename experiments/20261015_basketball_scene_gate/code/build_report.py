"""Readable local evidence and small, shareable result archive."""
import argparse, collections, hashlib, html, importlib.metadata, json, pathlib, shutil

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x): return f'{100*x:.2f}%'

def main(a):
    root=a.root; run=root/'runs/G1_output_gate'; view=root/'review'; trained=root/'trained/RF_train18_cal6'
    assert read(run/'process.json')['exit_code']==0
    r=read(run/'comparison.json')['variants']; gate=read(run/'gate_report.json'); train=read(trained/'training_report.json')
    old=read(a.previous/'comparison.json')['variants']; videos=read(view/'verification.json'); shots=read(view/'screenshots.json')
    assert len(videos)==9 and sum(v['frames'] for v in videos)==6750 and all(v['codec']=='h264' and v['fps']==25 for v in videos)
    assert read(root/'runtime_smoke_ORT4/verification.json')['exit_code']==0
    variants=[('官方原版 B0',old['B0']['combined']),('完整ByteTrack C1',old['C1']['combined']),('短失联续接 A',r['A']['combined']),('A＋画面输出门控 G',r['G']['combined'])]
    table=[]
    for name,x in variants:
        c=x['CLEAR']; identity=x['Identity']
        table.append([name,pct(identity['IDF1']),pct(c['MOTA']),str(c['CLR_FN']),str(c['CLR_FP']),str(c['IDSW']),str(x.get('empty_GT_predictions',x.get('predictions_on_empty_gt_frames')))])
    headers=['方案','IDF1','标准MOTA','漏检FN','误检FP','ID切换','空GT预测框']
    lines=['# 篮球画面输出门控：固定单次试验','',
        '本地CPU，2026-10-15。结论：保留G为有收益但有误关代价的候选，A继续保留。官方默认入口未改，不作为平台分数或隐藏测试收益证明。','',
        '| '+' | '.join(headers)+' |','|'+'|'.join(['---']+['---:']*6)+'|',*['| '+' | '.join(row)+' |' for row in table],'',
        '相对A，G的IDF1提高1.14个百分点，标准MOTA提高6.69个百分点；FN增加210（1.24%），FP减少3866（28.16%），空GT误输出减少3853（94.09%），IDSW减少4。过滤输出本身不会修复身份关联，不能把IDSW减少解释为跟踪能力提升。','',
        '## 方法与数据','',
        '保持A的检测、关联、ID、出生和输出框不变，每一帧仍更新跟踪器；只对返回的结果增加整帧放行/屏蔽。正式模块participant.bb_scene_gate_v1.solution:Solution。输入只有RGB图像，不读取GT、文件名、比赛名、帧号、检测结果或dev统计。','',
        '图像特征478维：16×9 RGB缩略图432维、HSV直方图28维、4×3边缘密度12维、RGB均值/标准差6维。随机森林128棵、深度上限10、叶节点最少8、balanced_subsample、sqrt特征子集、seed20261015。仅CPU训练一次，不训练球员检测器。运行时将树导出为NumPy数组，无sklearn依赖。','',
        '只用原48段/24场train，按SHA256(gate_cal_20261015|比赛名)固定18场拟合、6场校准。拟合每5帧一次5400样本；校准9000帧全取。48段全部完整解码36000帧；标签只取官方GT是否非空，为弱监督。dev9段/5场6750帧只评一次，内部留出8段未访问。原3段GT冲突隔离保持。没有在dev上搜索阈值、重训或改规则。','',
        f'校准阈值{train["threshold"]}，分数连续3帧低于阈值才屏蔽，回到阈值立即放行。阈值以0.005为网格，仅在6场校准数据上选择满足误关有GT帧比例和误关GT框比例均≤0.1%的最大值；没有另用dev调参。随机森林输出是弱标签分类分数，未做概率校准，不保证为真实比赛概率。','',
        f'校准有GT8353帧，误关4帧/37个GT框；空GT647帧屏蔽634帧。训练加校准{train["train_calibration_sec"]:.2f}秒（不含视频解码与特征提取）。导出NumPy与sklearn在9000校准样本上的最大分数差{train["portable_max_abs_probability_difference"]:.3g}。','',
        '## 标签与误关审计','',
        '训练侧固定16正/16负抽样共32张已全部目视查看。大多数空GT是特写、替补席或图文画面；#1、26、27、29仍有球场动作，单帧无法确定是否回放。不能将GT为空解释成画面没有人，也不能用球场颜色直接裁决。#5非空GT仅2框但画面有更多人，未声称全量球员GT覆盖已人工确认。抽查只支持本轮弱标签试验，不等于完成全部标签审计。','',
        'dev共836空GT帧，G屏蔽791帧；5914个非空GT帧中误关32帧（0.54%），超过校准侧0.1%约束。误关帧含297个GT框，实际删223个预测，其中210个原A正确匹配、13个原A标准FP。32帧中31帧来自马刺vs勇士main，另1帧来自篮网vs国王switch且A原本无输出。','',
        '马刺vs勇士main第531帧明确是正常比赛全景，G仍整帧关掉9个A预测框；这是已目视确认的真实误关，不是标签为空。用全局缩略图/颜色/边缘会受场馆和镜头影响，但具体因果尚未用消融证明。正确屏蔽例：火箭vs尼克斯switch第244帧为球员特写，GT为空，A输出2框，G输出0框。','',
        '## 逐场：A → G','',
        '| 比赛 | IDF1 | 标准MOTA | FN变化 | FP变化 | 空GT框变化 |','|---|---:|---:|---:|---:|---:|']
    for game,g in r['G']['games'].items():
        b=r['A']['games'][game]; c=g['CLEAR']; bc=b['CLEAR']
        lines.append(f'| {game} | {pct(b["Identity"]["IDF1"])} → {pct(g["Identity"]["IDF1"])} | {pct(bc["MOTA"])} → {pct(c["MOTA"])} | {c["CLR_FN"]-bc["CLR_FN"]:+d} | {c["CLR_FP"]-bc["CLR_FP"]:+d} | {g["empty_GT_predictions"]-b["empty_GT_predictions"]:+d} |')
    lines.extend(['','## 验证与边界','',
        '- G内部未过滤的A输出与上一轮A预测逐字节一致；两版格式均0错误/0警告，9段全部各750帧完整处理。',
        '- CLEAR匹配逐GT人次复算与TrackEval的TP/FN/FP/IDSW一致，原A指标逐项一致。保护框架前后完整性通过，冻结资产哈希无变化。',
        '- TrackEval锁定12c8791b303e0a0b50f753af204249e622d0281a，IoU0.5全帧无ignore，为标准本地诊断。官方隐藏匹配/FP口径尚未确认。',
        f'- 仅固定标准匹配、只计空GT帧FP的条件性MOTA：A {pct(r["A"]["combined"]["conditional_MOTA_empty_FP_only_NOT_official"])}，G {pct(r["G"]["combined"]["conditional_MOTA_empty_FP_only_NOT_official"])}；这是敏感性检查，不是官方分数。',
        '- 标准IDF1上涨主要伴随误输出减少，仍只有34.30%，身份连续性和召回仍需改善。跨场次小样本开发对照不能保证隐藏收益。',
        f'- RGB解码＋缓存A跟踪＋G共{gate["RGB_decode_and_cached_A_gate_sec"]:.2f}秒；其中A＋G process共{gate["cached_A_plus_gate_process_sec_NOT_detector_speed"]:.2f}秒，完全不含检测，不报告为完整推理FPS。GPU/TRT未验证。',
        '- 正常prepare/reset/process最小烟测通过：实际ONNX第一帧与既有缓存及G重放输出完全一致；跨视频reset一致，运行未导入sklearn。仅烟测，不是完整视频性能验证。',
        '- 首次烟测退出1：使用默认ORT线程池与旧缓存逐字节比较失败。核对旧执行包装后，测试侧改为原缓存的intra_op_threads=4，第二次退出0。仅修改烟测，不修改G模型/阈值或dev正式预测。首次失败日志保留；未量化默认线程池差异，不据此作精度结论。','',
        '## 次数、资产与下一步','',
        '- 分类器训练1次，随机森林无epoch/学习率；checkpoint为唯一一次拟合导出的树，阈值选自训练侧独立比赛。球员检测器训练0，正式dev缓存跟踪＋门控1次，完整9段检测推理0；烟测2次（首次失败、第二次通过），视频取证另计。GPU/服务器/内部留出/平台提交均0。',
        f'- 新门控权重：{trained / "scene_gate_v1.npz"}，{(trained/"scene_gate_v1.npz").stat().st_size} bytes，SHA256 {train["model_sha256"]}。复制到内层participant/weights/scene_gate_v1.npz，权重不进Git；需复现训练或从该本地路径复制，不能仅clone后直接推理。',
        '- 原检测权重SHA256 e64d60e76524a629adb0d222d03d132bf66c05440bd4251a02869d56dc05b3b4；既有检测缓存SHA256 5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea。检测conf=.35/NMS=.5/top12保持。',
        f'- 原始结果：{run}；训练/校准：{trained}；训练特征：{root/"prepared_train"}；完整四栏视频：{view}。大预测/视频/特征不进Git，SHA见analysis/asset_locations.json。',
        '- 下一步先处理正常全景误关，可在训练侧补充难负/正样本、尝试局部或时序场景证据；不能根据已查看的dev反复调门槛再称独立验证。确定候选后冻结再做一次保留集对照和GPU完整速度验证。当前保留G和无门控A，默认入口不切换。'])
    (root/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Same local review controls as prior experiment; no external resources.
    opts=''.join(f'<option value="review/{pathlib.Path(v["path"]).name}">{i}. {html.escape(v["video_id"])}</option>' for i,v in enumerate(videos,1))
    tablehtml='<tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in row)+'</tr>' for row in table)
    index={v['video_id']:i for i,v in enumerate(videos)}
    samples=[]
    for s in sorted(shots,key=lambda x: (not any(c['category']=='false_close_GT_nonempty' for c in x['cases']),x['video_id'])):
        label=s['video_id']+' / 第'+str(s['frame_id'])+'帧：'+('正常画面误关' if any(c['category']=='false_close_GT_nonempty' for c in s['cases']) else '空GT画面屏蔽')
        samples.append(f'<figure><a href="review/{pathlib.Path(s["path"]).name}"><img src="review/{pathlib.Path(s["path"]).name}" loading="lazy" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)} <button class="seek" data-index="{index[s["video_id"]]}" data-frame="{s["frame_id"]}">定位视频</button></figcaption></figure>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>篮球画面门控对照</title><style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;max-width:1300px;margin:24px auto;padding:0 20px;color:#18242c;background:#f5f6f8}video{width:100%;max-height:76vh;background:#111}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}select,button{font:inherit;padding:6px;margin:4px}figure{margin:20px 0}img{width:100%}a{color:#145ba0}.scroll{overflow-x:auto}</style><h1>篮球画面门控：收益与误关</h1><p>9段 / 5场内部调参集。只过滤A的输出，跟踪器每帧继续更新。训练侧18场拟合、6场校准，阈值固定0.52；留出集未使用。</p><p>空GT误输出减少94.1%，IDF1提高1.14个百分点；代价是误关32个有GT帧、新增210个人次漏检。保留候选，默认官方入口未改。</p><div class="scroll"><table>TABLE</table></div><p>左上原画面，右上GT，左下A，右下G。A与G沿用相同ID；GT的ID编号独立。CLOSED表示本帧输出被屏蔽。标准指标不是平台得分。</p><select id="clips" aria-label="选择对照视频">OPTIONS</select><button id="prev">前一段</button><button id="next">后一段</button><video id="video" controls preload="metadata" src="review/comparison_01.mp4"></video><div><button id="back">后退1帧</button><button id="forward">前进1帧</button><button data-rate="0.25">0.25倍</button><button data-rate="0.5">0.5倍</button><button data-rate="1">1倍</button><span id="frame"></span></div><p><a href="实验结果.md">完整结果与限制</a>；<a href="prepared_train/audit/contact_01.jpg">训练抽查第1页</a>。样例按每段每类首次发生选取。</p><h2>先看误关，再看正确屏蔽</h2>SAMPLES<script>const v=document.getElementById('video'),s=document.getElementById('clips');let rate=1;function load(f){v.src=s.value;v.onloadedmetadata=()=>{v.playbackRate=rate;if(Number.isFinite(f)){v.currentTime=f/25;v.pause();}};v.load();}s.onchange=()=>load();document.getElementById('prev').onclick=()=>{s.selectedIndex=(s.selectedIndex+s.length-1)%s.length;load();};document.getElementById('next').onclick=()=>{s.selectedIndex=(s.selectedIndex+1)%s.length;load();};function step(d){v.pause();v.currentTime=Math.max(0,Math.min(749/25,(Math.round(v.currentTime*25)+d)/25));}document.getElementById('back').onclick=()=>step(-1);document.getElementById('forward').onclick=()=>step(1);document.querySelectorAll('[data-rate]').forEach(b=>b.onclick=()=>{rate=Number(b.dataset.rate);v.playbackRate=rate;});document.querySelectorAll('.seek').forEach(b=>b.onclick=()=>{s.selectedIndex=Number(b.dataset.index);load(Number(b.dataset.frame));v.scrollIntoView({behavior:'smooth'});});v.addEventListener('timeupdate',()=>document.getElementById('frame').textContent=`第 ${Math.min(749,Math.floor(v.currentTime*25))} / 749 帧`);</script></html>'''
    (root/'查看门控对照.html').write_text(page.replace('TABLE',tablehtml).replace('OPTIONS',opts).replace('SAMPLES',''.join(samples)),encoding='utf-8')
    archive=a.archive; archive.mkdir(parents=True,exist_ok=True)
    assert not any(archive.iterdir()),'Do not overwrite a previous result archive'
    sources=[root/'audit_review.json',root/'prepared_train/train_protocol.json',root/'prepared_train/summary.json',root/'prepared_train/decode_verification.json',root/'prepared_train/audit_samples.json',
        *[trained/n for n in ['training_report.json','process.json']],*[run/n for n in ['comparison.json','gate_report.json','process.json','protocol.json','verification.json','integrity_before.txt','integrity_after.txt']],
        view/'verification.json',view/'screenshots.json',view/'review_examples.json',root/'runtime_smoke_ORT4/verification.json']
    for p in sources:
        prefix='train_' if p.parent==trained else 'render_' if p.parent==view else 'smoke_' if p.parent.name=='runtime_smoke_ORT4' else ''
        shutil.copyfile(p,archive/(prefix+p.name))
    for p in [root/'train.log',root/'evaluate.log',root/'render.log',root/'runtime_smoke.log',root/'runtime_smoke_ORT4.log']:
        shutil.copyfile(p,archive/(p.stem+'_console.txt'))
    assets=[*sources,trained/'scene_gate_v1.npz',root/'prepared_train/features.npz',root/'prepared_train/rows.jsonl',
        *run.glob('*predictions.jsonl'),run/'gate_decisions.jsonl',run/'closed_positive_frames.jsonl',*[pathlib.Path(v['path']) for v in videos]]
    save(archive/'asset_locations.json',[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':sha(p)} for p in assets])
    save(archive/'environment.json',{n:importlib.metadata.version(n) for n in ['numpy','scipy','onnxruntime','opencv-python','av','scikit-learn','joblib','threadpoolctl']})
    print(root/'查看门控对照.html')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['root','previous','archive']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
