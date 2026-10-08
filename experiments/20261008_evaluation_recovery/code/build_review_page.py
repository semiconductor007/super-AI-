"""A read-only local page for fixed continuous windows, without predictions."""
import html
import json
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]


def main():
    plan=json.loads((EXP/'review_plan.json').read_text(encoding='utf-8'))
    cards=[]
    for i,row in enumerate(plan['windows']):
        vid=html.escape(row['video_id']);url='../../'+row['prepared_media']
        start=row['start_sec'];end=row['end_sec']
        cards.append(f'<section><h2>{vid} · {start}–{end}秒</h2><p>覆盖状态：待完整复核。没有提供模型预测或触台提示。</p><video id="v{i}" controls preload="none" data-start="{start}" data-end="{end}" src="{url}"></video><div><button onclick="playWindow({i})">播放固定20秒</button> <button onclick="stepFrame({i},-1)">前一帧</button> <button onclick="stepFrame({i},1)">后一帧</button><span id="t{i}"></span></div></section>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定连续片段复核准备</title>
<style>body{max-width:1100px;margin:32px auto;padding:0 20px;font:17px/1.6 system-ui;color:#192435;background:#f5f7fa}section{background:white;padding:20px;margin:24px 0;border-radius:10px}h1{font-size:27px}h2{font-size:21px}video{width:100%;background:#111}button{padding:9px;margin:10px 3px}.note{background:#fff0d7;padding:16px}span{margin-left:12px}</style>
<h1>评价恢复：固定连续片段</h1><p class="note">这是本地只读复核材料，不是已完成标注。六段各20秒，共120秒，按视频时长中点选取；没有依模型输出或标签选片。现在不能据此计算F1，也不用开服务器。</p>
<p>复核必须包括整段的触台与无触台时间，不能只看已有正标签附近。正式时刻和坐标还需原始120FPS上下文核验；下面播放25FPS派生视频，浏览器定位仅辅助查看。此前已评估过这些来源，不能称盲测。</p>
'''+''.join(cards)+'''<script>
const videos=[...document.querySelectorAll('video')];
function playWindow(i){const v=videos[i];v.currentTime=+v.dataset.start;v.play();}
function stepFrame(i,delta){const v=videos[i];v.pause();v.currentTime=Math.max(+v.dataset.start,Math.min(+v.dataset.end,v.currentTime+delta/25));}
videos.forEach((v,i)=>{v.addEventListener('timeupdate',()=>{document.getElementById('t'+i).textContent=v.currentTime.toFixed(3)+' 秒';if(v.currentTime>=+v.dataset.end)v.pause();});});
</script></html>\n'''
    with (EXP/'连续片段复核准备.html').open('xb') as stream:stream.write(page.encode('utf-8'))
    print('Prepared 6 local video windows, 120sec, model outputs hidden, no annotation claims')


if __name__=='__main__':main()
