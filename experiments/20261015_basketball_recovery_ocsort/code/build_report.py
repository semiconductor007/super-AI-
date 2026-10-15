"""Factual report and local video viewer for the frozen A/B comparison."""
import argparse, html, json, pathlib

NAMES={'B0':'官方baseline B0','C1':'当前C1','A_recovery':'A：短失联低分续接','B_OCSORT':'B：OC-SORT固定配置'}
def pct(x): return f'{100*x:.2f}%'
def main():
    ap=argparse.ArgumentParser()
    for n in ['run','view','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    a=ap.parse_args(); proc=json.loads((a.run/'process.json').read_text(encoding='utf-8')); assert proc['exit_code']==0
    r=json.loads((a.run/'comparison.json').read_text(encoding='utf-8'))['variants']
    d=json.loads((a.run/'low_pool_diagnosis.json').read_text(encoding='utf-8'))
    t=json.loads((a.run/'transitions.json').read_text(encoding='utf-8'))
    p=json.loads((a.run/'replay_verification.json').read_text(encoding='utf-8'))
    views=json.loads((a.view/'verification.json').read_text(encoding='utf-8'))
    shots=json.loads((a.view/'screenshots.json').read_text(encoding='utf-8'))
    assert len(views)==9 and sum(v['frames'] for v in views)==6750
    assert all(v['codec']=='h264' and v['fps']==25 for v in views)
    lines=['# 篮球低分续接与OC-SORT固定对照','',
        '日期：2026-10-15；本机CPU，仅预先固定的9段/5场dev，6750帧。复用同一检测缓存，不训练、不重跑检测、不使用内部留出。','',
        '结论：A取得小幅dev改善，保留为新候选并保留C1作对照；OC-SORT本轮固定配置退步，不采用。官方默认入口保持原版。没有内部留出/平台收益或完整速度证据。','',
        '| 方案 | IDF1 | 标准MOTA | 漏检FN | 误检FP | ID切换 | 空GT帧预测框 |','|---|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for name,e in r.items():
        x=e['combined']; c=x['CLEAR']; i=x['Identity']
        vals=[NAMES[name],pct(i['IDF1']),pct(c['MOTA']),str(c['CLR_FN']),str(c['CLR_FP']),str(c['IDSW']),str(x['predictions_on_empty_gt_frames'])]
        lines.append('| '+' | '.join(vals)+' |'); rows.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>')
    lines.extend(['','## A：机制诊断与单项实验','',
        '在原1989个“B0命中而C1漏掉、最高IoU合格低分候选未关联”的GT人次中，实际读取C1正常低分关联前的候选池，检查是否存在可续接的Lost轨迹。','',
        '| 观察情况 | 人次 |','|---|---:|',
        f'| 短失联、预测位置接近、有效匹配唯一 | {d["counts"]["short_lost_spatially_eligible_unique"]} |',
        f'| 短失联且接近，但存在歧义 | {d["counts"]["short_lost_spatially_eligible_but_ambiguous"]} |',
        f'| 有短失联轨迹，但预测位置不够近 | {d["counts"]["short_lost_exists_but_no_spatially_eligible_match"]} |',
        f'| 只有失联更久的候选 | {d["counts"]["only_longer_lost_tracks"]} |',
        f'| 没有未匹配的Lost候选 | {d["counts"]["no_unmatched_lost_track"]} |','',
        'A固定规则：先执行原C1的两轮关联；仅用剩余低分检测框续接Lost旧轨迹。失联间隔≤3帧、预测inclusive IoU≥0.5，且轨迹和检测双方都只有一个合格候选。不建立低分新ID，不改0.7出生门槛、原高分关联、确认或输出框。参数在评分前固定，无搜索。','',
        '相对C1，A补回984个GT人次，同时新漏84，净减少漏检900；IDF1提高约0.28个百分点、标准MOTA提高约0.57个百分点。FP增加586、空GT误输出增加96、IDSW增加2，是必须保留的代价。五场IDF1/MOTA均小幅改善，不代表统计显著或隐藏测试保证。','',
        f'A运行了{p["recovery_events"]}次续接，这不是同等数量的真实补漏；476个局部合格观察也不是收益上限。一次续接会改变后续轨迹，真实补回按完整预测与GT匹配计数。','',
        '相对官方baseline，A仍多漏1199人次（16932对15733）。不能把相对C1的补漏说成已经达到原版召回。','',
        '## B：成熟跟踪器独立对照','',
        '作者OC-SORT锁定8462e7e729a93ccd3bd995c0a79a890336cb3a0b。固定det_thresh=.6，其余采用默认max_age30、min_hits3、IoU门槛.3、delta_t3、inertia.2、asso_func=iou、use_byte=false。没有ReID、相机补偿、场景门控或A策略组合。','',
        'B相对C1补回381人次，同时新漏10461，净增加漏检10080；虽然误报和空GT误输出减少，但IDF1下降到27.89%，本轮不采用。完整方法替换包含确认规则、输出与关联的多项差异，不能将退步只归因于某一个模块，也不能推出所有OC-SORT配置都无效。','',
        '适配检查：ocsort.py和association.py保留上游原字节，kalmanfilter.py只替换两个辅助导入。FilterPy1.4.5三个helper保留函数原文及MIT许可，未安装/升级运行库。使用上游内置SciPy分配后备；6750帧原始输出数组逐帧与未修改上游实现一致。','',
        '## 逐场对照','',
        '| 比赛 | C1 IDF1 | A IDF1 | B IDF1 | C1 MOTA | A MOTA |','|---|---:|---:|---:|---:|---:|'])
    for g,e in r['C1']['games'].items():
        lines.append('| '+g+' | '+' | '.join([pct(e['Identity']['IDF1']),pct(r['A_recovery']['games'][g]['Identity']['IDF1']),pct(r['B_OCSORT']['games'][g]['Identity']['IDF1']),pct(e['CLEAR']['MOTA']),pct(r['A_recovery']['games'][g]['CLEAR']['MOTA'])])+' |')
    lines.extend(['','## 验证与计分边界','',
        '- C1诊断入口与上一轮完整C1预测逐字节一致；B0/C1指标与上一轮逐项一致。',
        '- 小型已知答案覆盖：接回旧ID；拒绝长失联/远距/歧义/低分新建；ID跨视频重置；OC-SORT60帧上游一致；FilterPy helper已知答案。',
        '- 三个本地重放版本各6750帧，格式0错误/0警告；4版本×9段的TP/FN/FP/IDSW精确匹配重建与TrackEval一致。保护框架前后通过、冻结文件哈希无变化。',
        '- 标准TrackEval CLEAR/Identity，IoU≥.5，全帧，无ignore预处理，锁定12c8791b303e0a0b50f753af204249e622d0281a。不是官方分数。',
        '- 官方注释可能不计有GT帧未匹配FP。只保留标准匹配改变FP口径的条件性敏感性检查，不称官方MOTA或平台评分。','',
        '| 方案 | 只计空GT帧FP的条件性MOTA，非官方 |','|---|---:|'])
    for name,e in r.items(): lines.append(f'| {NAMES[name]} | {pct(e["combined"]["conditional_MOTA_empty_FP_only_NOT_official"])} |')
    lines.extend(['',
        '下一步：保留A与C1，优先单独处理非比赛画面误输出，并核实官方评分口径；候选冻结后再使用留出集及官方相近GPU环境测完整速度。当前没有执行这些后续实验，也未进行OC-SORT追加调参。','',
        '## 运行与材料','',
        f'- 当前Codex聊天，本地个人分支basketball-bytetrack-20261015，基准b6b36fdeef54503b777cd557c2d5fd31c2eca141。进程PID{proc["pid"]}，{proc["started_at"]}至{proc["finished_at"]}，退出0。',
        '- 本轮正式缓存重放3次（C1诊断/A/B各一次）；B另有一次同步未修改上游重放用于一致性验证。共4次整集缓存跟踪执行，另有小型测试，不作为训练或完整检测推理。无失败/中断的正式运行。',
        '- 完整检测推理0、训练0、GPU0、付费服务器0、留出预测0、平台提交0。缓存和取证开销不代表完整推理速度。',
        f'- 原始运行/缓存输出/诊断：`{a.run.resolve()}`。四栏视频和正反样例：`{a.view.resolve()}`。每段750帧/H264/25FPS，全部重新解码。',
        '- 模型和检测处理沿用上轮：player.onnx SHA e64d60e76524a629adb0d222d03d132bf66c05440bd4251a02869d56dc05b3b4，conf=.35/NMS=.5/top12；缓存SHA 5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea。',
        '- 上游作者源码/许可、FilterPy ZIP/函数来源、运行配置和全命令均留证。原始数据、大预测、视频不进Git，路径/哈希关联；服务器未同步。'])
    (a.output/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    options=''.join(f'<option value="{pathlib.Path(v["path"]).relative_to(a.output).as_posix()}">{i}. {html.escape(v["video_id"])}</option>' for i,v in enumerate(views,1))
    vidindex={v['video_id']:i for i,v in enumerate(views)}; samples=[]
    for s in shots:
        path=pathlib.Path(s['path']).relative_to(a.output).as_posix()
        label=html.escape(s['video_id']+' / 帧'+str(s['frame_id'])+'：'+'；'.join(c['sample_type']+' (GT '+str(c['gt_track_id'])+')' for c in s['cases']))
        samples.append(f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{label}"></a><figcaption>{label} <button class="seek" data-index="{vidindex[s["video_id"]]}" data-frame="{s["frame_id"]}">定位视频</button></figcaption></figure>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>低分续接与OC-SORT对照</title><style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;max-width:1300px;margin:24px auto;padding:0 20px;color:#18242c;background:#f5f6f8}video{width:100%;max-height:75vh;background:#111}table{border-collapse:collapse;background:white;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}select,button{font:inherit;padding:6px;margin:4px}figure{margin:20px 0}img{width:100%}a{color:#145ba0}.scroll{overflow-x:auto}</style>
<h1>低分续接与OC-SORT对照</h1><p>9段 / 5场内部调参视频；相同检测缓存；留出集未使用。</p><p>A相对C1净补漏900，IDF1提高约0.28个百分点，误报增加586；保留为候选。OC-SORT本轮固定配置退步。</p>
<div class="scroll"><table><thead><tr><th>方案</th><th>IDF1</th><th>标准MOTA</th><th>漏检</th><th>误检</th><th>ID切换</th><th>空GT预测框</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>左上GT，右上C1，左下A短失联续接，右下B OC-SORT。各栏ID独立，看同一栏中球员的身份是否连续。</p><select id="clips" aria-label="选择视频">OPTIONS</select><button id="prev">前一段</button><button id="next">后一段</button><video id="video" controls preload="metadata" src="FIRST"></video>
<div><button id="back">后退1帧</button><button id="forward">前进1帧</button><button data-rate="0.25">0.25倍</button><button data-rate="0.5">0.5倍</button><button data-rate="1">1倍</button><span id="frame"></span></div>
<p><a href="实验结果.md">完整诊断、逐场结果和计分边界</a>。此处标准指标不能直接当平台得分。</p><h2>机制诊断与正反样例</h2><p>recovered_FN：C1漏而候选补回；introduced_FN：C1命中而候选漏掉。pool样例仅表示原C1候选池状态，不能单帧证明身份对应。</p>SAMPLES
<script>const v=document.getElementById('video'),s=document.getElementById('clips');let rate=1;function load(f){v.src=s.value;v.onloadedmetadata=()=>{v.playbackRate=rate;if(Number.isFinite(f)){v.currentTime=f/25;v.pause();}};v.load();}s.onchange=()=>load();document.getElementById('prev').onclick=()=>{s.selectedIndex=(s.selectedIndex+s.length-1)%s.length;load();};document.getElementById('next').onclick=()=>{s.selectedIndex=(s.selectedIndex+1)%s.length;load();};function step(d){v.pause();v.currentTime=Math.max(0,Math.min(749/25,(Math.round(v.currentTime*25)+d)/25));}document.getElementById('back').onclick=()=>step(-1);document.getElementById('forward').onclick=()=>step(1);document.querySelectorAll('[data-rate]').forEach(b=>b.onclick=()=>{rate=Number(b.dataset.rate);v.playbackRate=rate;});document.querySelectorAll('.seek').forEach(b=>b.onclick=()=>{s.selectedIndex=Number(b.dataset.index);load(Number(b.dataset.frame));v.scrollIntoView({behavior:'smooth'});});v.addEventListener('timeupdate',()=>document.getElementById('frame').textContent=`第 ${Math.min(749,Math.floor(v.currentTime*25))} / 749 帧`);</script></html>'''
    first=pathlib.Path(views[0]['path']).relative_to(a.output).as_posix()
    page=page.replace('TABLE',''.join(rows)).replace('OPTIONS',options).replace('FIRST',first).replace('SAMPLES',''.join(samples))
    (a.output/'查看实验对照.html').write_text(page,encoding='utf-8')
    print(a.output/'查看实验对照.html')

if __name__=='__main__': main()
