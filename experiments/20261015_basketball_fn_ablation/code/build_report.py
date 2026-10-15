"""Report both successful and failed single-factor outcomes without selecting a new default."""
import argparse, html, json, pathlib

NAMES={'B0':'官方原版B0','C1':'当前ByteTrack C1','R1_raw':'R1：仅改原始框','T1_birth06':'T1：仅降低出生门槛'}
CATEGORIES={
    'no_eligible_box_in_filtered_cache':'缓存中没有IoU≥0.5的检测框',
    'eligible_cached_box_not_emitted_as_eligible_raw_box':'缓存有合格框，但未作为合格原始框输出',
    'emitted_raw_box_eligible_but_smoothed_output_ineligible':'已关联的原始框合格，平滑后输出不合格',
    'eligible_output_exists_but_one_to_one_CLEAR_unmatched':'有合格输出，但一对一评价匹配未选中'}
def pct(x): return f'{100*x:.2f}%'
def main():
    ap=argparse.ArgumentParser()
    for name in ['run','view','output']:
        ap.add_argument('--'+name,type=pathlib.Path,required=True)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    process=json.loads((a.run/'process.json').read_text(encoding='utf-8')); assert process['exit_code']==0
    result=json.loads((a.run/'comparison.json').read_text(encoding='utf-8'))
    attr=json.loads((a.run/'attribution.json').read_text(encoding='utf-8'))
    detail=json.loads((a.run/'candidate_status_diagnosis.json').read_text(encoding='utf-8'))
    views=json.loads((a.view/'verification.json').read_text(encoding='utf-8'))
    examples=json.loads((a.view/'screenshots.json').read_text(encoding='utf-8'))
    assert len(views)==9 and sum(v['frames'] for v in views)==6750
    assert all(v['codec']=='h264' and v['fps']==25 for v in views)
    variants=result['variants']; c1=variants['C1']['combined']
    lines=['# 篮球漏检归因与两个单项对照','',
        '日期：2026-10-15。本地CPU复用6750帧检测缓存，仅内部dev的9段/5场；训练0次、完整检测推理0次、内部留出预测0次。','',
        '结论：原始框替换只带来很小的净补漏；降低新轨迹门槛能补回部分漏检，但误报和身份错误上升。两项都不足以直接替换当前C1，更不能据此切换官方默认入口。','',
        '## 第一步：漏检归因','',
        f'原版找到而C1漏掉 **{attr["B0_to_C1"]["newly_missed"]}** 个GT人次；原版漏掉而C1补回 **{attr["B0_to_C1"]["recovered"]}** 个，所以漏检净增 **2099**。一个人连续漏10帧计10个人次。','',
        '| 可观察情况 | 全部C1漏检 | 原版命中而C1漏掉 |','|---|---:|---:|']
    for key,label in CATEGORIES.items():
        lines.append(f'| {label} | {attr["all_C1_FN_categories"].get(key,0)} | {attr["newly_missed_categories"].get(key,0)} |')
    lines.extend(['',
        '这些类别依据当前帧的IoU和确切评价匹配划分，属于可观察现象，不是已经证明的唯一物理原因。一个框可能与多个GT相交，存在目标竞争。','',
        '“缓存没有合格框”不能直接等同于模型训练不足：缓存已经过0.35阈值、NMS和top12裁剪，当前材料无法继续区分原始网络、阈值、抑制或截断。该部分涉及检测输入或定位，但需要另行保存更早阶段输出才能继续诊断。','',
        '对“原版命中、C1漏掉、缓存有框但未输出”的最高IoU候选进一步检查：','',
        '| 候选状态（按每人次最高IoU候选） | 人次 |','|---|---:|'])
    states=detail['subsets']['newly_missed']
    for state,n in states['best_candidate_status_and_score'].items(): lines.append(f'| {state} | {n} |')
    coverage=attr['detector_coverage_per_video']
    raw_max=sum(x['max_one_to_one_cached_matches_IoU_ge05'] for x in coverage.values())
    lines.extend(['',
        f'对所有GT做当前帧最大一对一原始检测覆盖，可匹配{raw_max}/54674人次；这只是直接使用缓存框的覆盖诊断。带运动预测的输出可能移框或在无框时预测，因此不能把这个数当所有跟踪算法的理论上限。','',
        '## 第二步：两个因素分别测试','',
        '| 方案 | IDF1 | 标准MOTA | 漏检FN | 误检FP | ID切换 | 空GT帧预测框 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    table=[]
    for name,e in variants.items():
        x=e['combined']; c=x['CLEAR']; i=x['Identity']
        values=[NAMES[name],pct(i['IDF1']),pct(c['MOTA']),str(c['CLR_FN']),str(c['CLR_FP']),str(c['IDSW']),str(x['predictions_on_empty_gt_frames'])]
        lines.append('| '+' | '.join(values)+' |')
        table.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>')
    lines.extend(['',
        'R1只把输出框改为当前帧关联检测的原始框，Kalman内部状态、关联、ID序列和轨迹确认逐帧完全一致。它补回451人次，同时新增420人次漏检，净补回31；IDF1略降。平滑框的影响存在，但不是这次漏检增加的主因。','',
        'R1虽然输出ID序列与C1相同，评价IDSW仍可能不同：框位置变化会改变GT与预测的一对一匹配，因此不能把该变化理解为跟踪器额外换了30个ID。','',
        'T1只把新轨迹建立门槛由0.7降到0.6，高分关联门槛仍为>0.6，后续帧轨迹仍需确认，输出仍用Kalman框。它补回942人次，同时新增77人次漏检，净补回865；但标准FP增加2961、空GT误输出增加338、IDF1下降约1.71个百分点。因此本轮不采用这一门槛改动。','',
        '没有测试两个因素组合，没有搜索更多门槛，没有增加场景门控或插值。','',
        '## 逐场IDF1','',
        '| 比赛 | C1 | R1原始框 | T1出生0.6 |','|---|---:|---:|---:|'])
    for game in variants['C1']['games']:
        lines.append('| '+game+' | '+' | '.join(pct(variants[n]['games'][game]['Identity']['IDF1']) for n in ['C1','R1_raw','T1_birth06'])+' |')
    lines.extend(['','## 评分口径与证据','',
        '- 标准TrackEval CLEAR/Identity，IoU≥0.5，锁定提交12c8791b303e0a0b50f753af204249e622d0281a；不是平台分数。',
        '- 逐GT匹配复现CLEAR的身份连续性优先及空帧处理；4方案×9段的TP/FN/FP/IDSW全部与锁定实现一致；B0、C1全部指标与上一轮相同。',
        '- C1参考重放逐字节等于上一轮完整运行；R1逐帧ID与全部tracked/lost/removed内部状态哈希均与C1相同，原始框逐条等于确切关联的缓存检测框。',
        '- 3个重放版本共20250帧，输出格式0错误/0警告，框架完整性前后通过，运行中冻结文件哈希未变；9个四栏视频均完整重新解码750帧。',
        '- 官方注释可能不计有GT帧未匹配FP。仅在标准匹配固定时改变FP口径的敏感性值，不是官方MOTA或平台成绩，不能独立选型。','',
        '| 方案 | 条件性MOTA：只计空GT帧FP，非官方 |','|---|---:|'])
    for name,e in variants.items(): lines.append(f'| {NAMES[name]} | {pct(e["combined"]["conditional_MOTA_empty_FP_only_NOT_official"])} |')
    lines.extend(['',
        '下一步建议保留C1，先诊断已有合格低分检测为何未被关联，再单独处理非比赛画面。是否训练检测模型，需要在更早阶段检测输出中确认真正缺失后决定。本轮未执行这些新增实验。','',
        '## 材料与失败记录','',
        f'- 有效运行：`{a.run.resolve()}`，PID{process["pid"]}，{process["started_at"]}至{process["finished_at"]}，退出0。',
        f'- 四栏完整视频与确定性选取的正反样例：`{a.view.resolve()}`。左上GT、右上C1、左下R1、右下T1。',
        '- 首次fixed_two_factors已完成重放/匹配/文件保存，但最终控制台汇总NumPy int32序列化失败，退出1。保留原目录和console.log；只修复控制台序列化，在fixed_two_factors_v2完整重放并重新检查，未改参数。',
        '- 有效实验：3次缓存重放（C1、R1、T1各1）；失败首轮另外3次缓存重放保留。总缓存重放6次，完整检测推理0次、训练0次、GPU0次、付费服务器0次、留出推理0次。',
        '- 缓存重放耗时包含状态取证及JSON输出，不能当完整推理FPS。原始数据、模型、缓存、预测和视频不进Git，小型证据及运行代码单独共享。'])
    report=a.output/'漏检诊断与对照结果.md'
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    options=''.join(f'<option value="{html.escape(pathlib.Path(v["path"]).relative_to(a.output).as_posix(),quote=True)}">{k}. {html.escape(v["video_id"])}</option>' for k,v in enumerate(views,1))
    index_by_vid={v['video_id']:i for i,v in enumerate(views)}
    samples=[]
    for shot in examples:
        samplepath=pathlib.Path(shot['path']).relative_to(a.output).as_posix()
        labels=[]
        for case in shot['cases']:
            kind=case['sample_type']; label=CATEGORIES.get(kind,kind)
            labels.append(label+'；GT ID '+str(case['gt_track_id']))
        caption=html.escape(shot['video_id']+' / 帧'+str(shot['frame_id'])+'：'+'；'.join(labels))
        samples.append(f'<figure><a href="{html.escape(samplepath,quote=True)}"><img loading="lazy" src="{html.escape(samplepath,quote=True)}" alt="{caption}"></a><figcaption>{caption} <button class="seek" data-index="{index_by_vid[shot["video_id"]]}" data-frame="{shot["frame_id"]}">定位到视频</button></figcaption></figure>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>篮球漏检与两个单项对照</title>
<style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:24px auto;padding:0 20px;max-width:1300px;color:#18242c;background:#f5f6f8}video{width:100%;background:#111;max-height:75vh}table{border-collapse:collapse;background:#fff;width:100%;margin:16px 0}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}select,button{font:inherit;padding:6px;margin:4px}figure{margin:20px 0}img{width:100%;height:auto}a{color:#145ba0}.scroll{overflow-x:auto}</style>
<h1>漏检归因与两个单项对照</h1><p>固定9段 / 5场内部调参视频；未训练、未使用留出集。</p>
<p>原始框对照净补漏31人次；降低新轨迹门槛净补漏865，但IDF1下降、误报增加。本轮保留C1。</p>
<div class="scroll"><table><thead><tr><th>方案</th><th>IDF1</th><th>标准MOTA</th><th>漏检</th><th>误检</th><th>ID切换</th><th>空GT预测框</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>左上：GT　右上：当前C1　左下：R1原始框　右下：T1出生门槛0.6。ID数字属于各自命名空间；R1与C1的ID序列和内部状态完全相同。</p>
<select id="clips" aria-label="选择视频">OPTIONS</select><button id="prev">前一段</button><button id="next">后一段</button>
<video id="video" controls preload="metadata" src="FIRST"></video>
<div><button id="back">后退1帧</button><button id="forward">前进1帧</button><button data-rate="0.25">0.25倍</button><button data-rate="0.5">0.5倍</button><button data-rate="1">1倍</button><span id="frame"></span></div>
<p><a href="漏检诊断与对照结果.md">完整漏检归因、逐场结果与评分限制</a>。标准MOTA不是平台成绩，官方FP口径仍需核实。</p><h2>可复查样例</h2><p>包括补回和新增漏检；点击图片可查看原尺寸，定位到视频可慢放前后过程。类别是当前帧可观察情况，不能单凭一帧证明唯一原因。</p>SAMPLES
<script>const v=document.getElementById('video'),s=document.getElementById('clips');let rate=1;
function load(f){v.src=s.value;v.onloadedmetadata=()=>{v.playbackRate=rate;if(Number.isFinite(f)){v.currentTime=f/25;v.pause();}};v.load();}s.onchange=()=>load();
document.getElementById('prev').onclick=()=>{s.selectedIndex=(s.selectedIndex+s.length-1)%s.length;load();};document.getElementById('next').onclick=()=>{s.selectedIndex=(s.selectedIndex+1)%s.length;load();};
function step(d){v.pause();v.currentTime=Math.max(0,Math.min(749/25,(Math.round(v.currentTime*25)+d)/25));}document.getElementById('back').onclick=()=>step(-1);document.getElementById('forward').onclick=()=>step(1);
document.querySelectorAll('[data-rate]').forEach(b=>b.onclick=()=>{rate=Number(b.dataset.rate);v.playbackRate=rate;});document.querySelectorAll('.seek').forEach(b=>b.onclick=()=>{s.selectedIndex=Number(b.dataset.index);load(Number(b.dataset.frame));v.scrollIntoView({behavior:'smooth'});});
v.addEventListener('timeupdate',()=>document.getElementById('frame').textContent=`第 ${Math.min(749,Math.floor(v.currentTime*25))} / 749 帧`);</script></html>'''
    first=pathlib.Path(views[0]['path']).relative_to(a.output).as_posix()
    page=page.replace('TABLE',''.join(table)).replace('OPTIONS',options).replace('FIRST',html.escape(first,quote=True)).replace('SAMPLES',''.join(samples))
    (a.output/'查看漏检对照.html').write_text(page,encoding='utf-8')
    print(report); print(a.output/'查看漏检对照.html')

if __name__=='__main__': main()
