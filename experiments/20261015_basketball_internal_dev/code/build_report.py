"""Build a factual local report and one-player viewer from verified result artifacts."""
import argparse, hashlib, html, json, pathlib

def percent(value):
    return f'{value*100:.2f}%'

def fields(r):
    c=r['CLEAR']; i=r['Identity']
    return [percent(i['IDF1']),percent(c['MOTA']),str(c['IDSW']),str(c['CLR_FN']),str(c['CLR_FP'])]

def main():
    ap=argparse.ArgumentParser()
    for name in ['input','run','analysis','view','output']:
        ap.add_argument('--'+name,required=True,type=pathlib.Path)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    result=json.loads((a.analysis/'comparison.json').read_text(encoding='utf-8'))
    verification=json.loads((a.view/'verification.json').read_text(encoding='utf-8'))
    status=json.loads((a.run/'output/run_status.json').read_text(encoding='utf-8'))
    replay=json.loads((a.analysis/'replay_verification.json').read_text(encoding='utf-8'))
    assert len(verification)==9 and sum(v['frames'] for v in verification)==6750
    assert all(v['codec']=='h264' and v['fps']==25 for v in verification)
    assert status['status']=='ok' and status['totals']['frames']==6750
    assert replay['candidate_replay_byte_identical_to_official_full_run']
    exp=result['experiments']; b=exp['B0']; c=exp['C1_ByteTrack']; bc=b['combined']; cc=c['combined']
    line=['# 篮球内部调参集：固定检测器与跟踪器对照','',
        '完成日期：2026-10-15。本机CPU；9段视频、5场比赛、6750帧。训练0次，参数搜索0次，内部留出预测0次。','',
        '本轮回答上一轮在两段同场公开视频上的改善，是否出现在其他比赛。当前数据属于内部调参集，结果不能当作独立留出或隐藏测试成绩。','',
        '| 版本 | IDF1 | MOTA | ID切换 | 漏检FN | 误检FP |','|---|---:|---:|---:|---:|---:|',
        '| 官方跟踪器B0 | '+' | '.join(fields(bc))+' |',
        '| ByteTrack C1 | '+' | '.join(fields(cc))+' |','',
        f'合并IDF1变化：{100*(cc["Identity"]["IDF1"]-bc["Identity"]["IDF1"]):+.2f}个百分点；MOTA变化：{100*(cc["CLEAR"]["MOTA"]-bc["CLEAR"]["MOTA"]):+.2f}个百分点。','',
        '## 逐场结果','',
        '| 比赛 | 段数 | 原版IDF1 → C1 | 原版MOTA → C1 | 原版ID切换 → C1 |',
        '|---|---:|---:|---:|---:|']
    for game,br in b['games'].items():
        cr=c['games'][game]
        line.append(f'| {game} | {br["video_count"]} | {percent(br["Identity"]["IDF1"])} → {percent(cr["Identity"]["IDF1"])} | {percent(br["CLEAR"]["MOTA"])} → {percent(cr["CLEAR"]["MOTA"])} | {br["CLEAR"]["IDSW"]} → {cr["CLEAR"]["IDSW"]} |')
    line.extend(['',f'五场等权平均IDF1：{percent(b["macro_game_IDF1"])} → {percent(c["macro_game_IDF1"])}；等权平均MOTA：{percent(b["macro_game_MOTA"])} → {percent(c["macro_game_MOTA"])}。每段的ID独立，按场汇总时不跨视频强行连接ID。','',
        '## 机位与空标注帧','',
        '| 机位 | 原版IDF1 → C1 | 原版MOTA → C1 | 空GT帧数 | 空GT帧预测框 B0 → C1 |',
        '|---|---:|---:|---:|---:|'])
    for cam,br in b['cameras'].items():
        cr=c['cameras'][cam]
        line.append(f'| {cam} | {percent(br["Identity"]["IDF1"])} → {percent(cr["Identity"]["IDF1"])} | {percent(br["CLEAR"]["MOTA"])} → {percent(cr["CLEAR"]["MOTA"])} | {br["empty_gt_frames"]} | {br["predictions_on_empty_gt_frames"]} → {cr["predictions_on_empty_gt_frames"]} |')
    line.extend(['','## 覆盖与评价边界','',
        '- 从数据包预先固定的5个dev比赛取9段，剔除此前已发现GT重复冲突的篮网vs猛龙switch；不补抽、不调换分组。GT54674框、110个视频内身份、836个空GT帧。',
        '- 检测模型player.onnx、conf=.35、NMS=.5、top-k12不变。ByteTrack配置仍为.6/.8/失联30帧，不增加ReID、场景门控或插值。',
        '- C1通过官方完整入口运行并捕获每帧检测结果；B0与C1均从同一缓存重放。C1重放与完整运行预测逐字节相同。B0此前在公开集已经通过缓存重放与官方完整运行的逐字节核验；本轮B0没有另跑一次完整检测。',
        '- 两版本官方输出格式检查0错误、0警告，框架完整性前后通过；9段对照视频均重新解码750帧。',
        '- 指标是锁定TrackEval的标准CLEAR/Identity，IoU≥.5、全帧、无ignore预处理。官方自定义FP口径不同且完整评分器缺失，不能据此计算官方分数。负MOTA如实保留。',
        '- 本轮FP少6777框，其中只有837框来自空GT帧、另5940框来自有GT帧。官方validate.py注释称有GT帧未匹配预测不计FP，因此标准MOTA收益可能不被平台同等奖励；新增漏检应优先诊断。',
        '- 内部dev允许后续开发；内部holdout保持未推理。本轮跨比赛结果仅支持决定是否继续开发候选，不能保证隐藏集收益。','',
        '## 速度','',
        f'C1完整CPU推理{status["timing"]["infer_sec"]}秒、{status["performance"]["infer_fps"]}FPS，包含检测缓存观察器；准备{status["timing"]["prepare_sec"]}秒。本轮B0只做缓存跟踪重放，不能据此比较两版本完整速度，也不能据此推断平台GPU速度。','',
        '## 原始材料','',
        f'- 输入：`{a.input.resolve()}`',f'- 运行、PID、退出码、日志、协议、检测缓存与C1预测：`{a.run.resolve()}`',
        f'- 同输入重放、格式校验、总分/逐场/逐视频指标：`{a.analysis.resolve()}`',
        f'- 三栏对照视频及完整解码验证：`{a.view.resolve()}`','',
        'G/B/C分别是GT、原版和候选的独立ID命名空间，不要求三个数字相同；看同一列中同一球员是否换ID。所有视频均保留原帧序，不重采样。'])
    (a.output/'对照结果.md').write_text('\n'.join(line)+'\n',encoding='utf-8')
    opts=[]; table=[]; clips=[]
    for idx,v in enumerate(verification,1):
        vid=v['video_id']; br=b['videos'][vid]; cr=c['videos'][vid]
        relative=pathlib.Path(v['path']).relative_to(a.output).as_posix()
        opts.append(f'<option value="{html.escape(relative,quote=True)}">{idx}. {html.escape(vid)}</option>')
        table.append(f'<tr><td>{html.escape(vid)}</td><td>{percent(br["Identity"]["IDF1"])}</td><td>{percent(cr["Identity"]["IDF1"])}</td><td>{br["CLEAR"]["IDSW"]} → {cr["CLEAR"]["IDSW"]}</td></tr>')
        clips.append(relative)
    summary=f'IDF1 {percent(bc["Identity"]["IDF1"])} → {percent(cc["Identity"]["IDF1"])}；MOTA {percent(bc["CLEAR"]["MOTA"])} → {percent(cc["CLEAR"]["MOTA"])}；ID切换 {bc["CLEAR"]["IDSW"]} → {cc["CLEAR"]["IDSW"]}'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>篮球内部调参集对照</title>
<style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:24px auto;padding:0 20px;max-width:1500px;background:#f5f6f8;color:#18242c}video{width:100%;background:#111}select,button{font:inherit;padding:6px 10px;margin:4px}table{border-collapse:collapse;background:white;width:100%}th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #ddd}.controls{margin:12px 0}p{margin:10px 0}a{color:#145ba0}</style>
<h1>篮球内部调参集对照</h1><p>9段 · 5场比赛 · 每段750帧 / 30秒 · 标准TrackEval诊断</p><p>SUMMARY</p>
<p>左：GT标注　中：官方跟踪器B0　右：ByteTrack C1。三栏ID编号独立，看各栏内部是否保持同一球员的ID。</p>
<div class="controls"><select id="clips" aria-label="选择视频">OPTIONS</select><button id="prev">前一段</button><button id="next">后一段</button></div>
<video id="video" controls preload="metadata" src="FIRST"></video>
<div class="controls"><button id="back">后退1帧</button><button id="forward">前进1帧</button><button data-rate="0.25">0.25倍</button><button data-rate="0.5">0.5倍</button><button data-rate="1">1倍</button><span id="frame"></span></div>
<p><a href="对照结果.md">查看完整结果与评价边界</a> · 官方FP口径可能不同，标准MOTA收益不等于平台收益；新增漏检仍需排查。当前是内部调参集，留出集尚未推理。</p>
<table><thead><tr><th>视频</th><th>B0 IDF1</th><th>C1 IDF1</th><th>ID切换 B0 → C1</th></tr></thead><tbody>ROWS</tbody></table>
<script>const v=document.getElementById('video'),s=document.getElementById('clips');let rate=1;
function load(){v.src=s.value;v.load();v.playbackRate=rate;}s.onchange=load;
document.getElementById('prev').onclick=()=>{s.selectedIndex=(s.selectedIndex+s.length-1)%s.length;load();};document.getElementById('next').onclick=()=>{s.selectedIndex=(s.selectedIndex+1)%s.length;load();};
function step(d){v.pause();v.currentTime=Math.max(0,Math.min(749/25,(Math.round(v.currentTime*25)+d)/25));}
document.getElementById('back').onclick=()=>step(-1);document.getElementById('forward').onclick=()=>step(1);
document.querySelectorAll('[data-rate]').forEach(b=>b.onclick=()=>{rate=Number(b.dataset.rate);v.playbackRate=rate;});
v.addEventListener('timeupdate',()=>document.getElementById('frame').textContent=`第 ${Math.min(749,Math.floor(v.currentTime*25))} / 749 帧`);
</script></html>'''
    page=page.replace('SUMMARY',html.escape(summary)).replace('OPTIONS',''.join(opts)).replace('FIRST',html.escape(clips[0],quote=True)).replace('ROWS',''.join(table))
    (a.output/'查看对照.html').write_text(page,encoding='utf-8')
    print(summary)
    print(a.output/'查看对照.html')

if __name__=='__main__':
    main()
