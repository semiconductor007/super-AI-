"""Read-only comparison page for the four clips actually reviewed."""
import json
from urllib.parse import quote
from prepare import ROOT,EXP


def main():
    revised=json.loads((EXP/'labels/reviewed_subset.json').read_text(encoding='utf-8'))
    normalized=json.loads((EXP/'labels/normalized_v2.json').read_text(encoding='utf-8'))
    index={c['clip_id']:c for c in normalized['clips']};clips=[]
    for row in revised['clips']:
        letter=row['assignment'];pack=ROOT/'团队标注_20261003'/f'{letter}_标注包'
        data=json.loads((pack/'data.js').read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))
        media=next(c for c in data['clips'] if c['clip_id']==row['clip_id'])
        frames=[]
        for f in media['frames']:
            path=pack/f['image'];assert path.exists()
            frames.append(dict(frame=f['frame_id'],time=f['timestamp'],
                image='../../'+quote(path.relative_to(ROOT).as_posix(),safe='/')))
        clips.append(dict(row,frames_data=frames))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>队友标注复核对照</title>
<style>body{font:16px system-ui;margin:24px;background:#f6f7f9;color:#17212f}main{max-width:1400px;margin:auto}h1{font-size:24px}.hint{background:#fff5dc;padding:14px;border-radius:8px}.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(320px,1fr);gap:20px;margin-top:18px}img{width:100%;background:#222}select,button{font:inherit;padding:8px;margin:4px}input{width:100%}.card{background:white;padding:16px;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{padding:7px;text-align:left;border-bottom:1px solid #e0e4eb}.unknown{color:#915300}.note{line-height:1.6;font-size:14px}#status{margin:12px 0}@media(max-width:900px){.layout{display:block}}</style>
<main><h1>队友标注复核对照 · 4 段</h1><p class="hint">B～E共123段，本页只包含已经完整复看的4段。修订由agent提出，未经过独立人工裁决；区间不是精确接触帧，点击区间只是跳转到中间帧。原始JSON保留，尚未训练。</p>
<select id="select" aria-label="选择视频"></select><div class="layout"><section class="card"><img id="frame" alt="原始视频帧"><div id="status"></div><input id="seek" type="range" min="0" step="1" aria-label="原始帧"><button id="prev">上一帧</button><button id="next">下一帧</button><p id="note" class="note"></p></section><section class="card"><h2>原初标</h2><div id="original"></div><h2>另存的复核候选</h2><div id="new"></div><h3>不确定范围</h3><div id="unknown" class="unknown"></div><p class="note">范围外为本次agent复看的背景候选。未复核的其他119段不显示在这里，也不因未写事件而自动认定为背景。</p></section></div></main>
<script>const clips=__DATA__;const q=id=>document.getElementById(id);let active=0,frame=0;
function jump(a,b){frame=Math.floor((a+b)/2);paint();}
function eventTable(id,events){const table=document.createElement('table');const tr=document.createElement('tr');for(const s of ['类型','原始帧区间']){let th=document.createElement('th');th.textContent=s;tr.append(th);}table.append(tr);for(const e of events){let r=document.createElement('tr'),type=document.createElement('td'),span=document.createElement('td'),btn=document.createElement('button');type.textContent=e.kind===1?'触台':'击球';btn.textContent=e.a===e.b?String(e.a):`${e.a}～${e.b}`;btn.onclick=()=>jump(e.a,e.b);span.append(btn);r.append(type,span);table.append(r);}q(id).replaceChildren(table);}
function choose(){const c=clips[active];frame=0;q('seek').max=c.frames-1;q('note').textContent=c.note;eventTable('original',c.original_events);eventTable('new',c.events);q('unknown').replaceChildren();for(const [a,b] of c.unknown_intervals){let btn=document.createElement('button');btn.textContent=`${a}～${b}`;btn.onclick=()=>jump(a,b);q('unknown').append(btn);}paint();}
function paint(){const c=clips[active];frame=Math.max(0,Math.min(c.frames-1,frame));const f=c.frames_data[frame];q('frame').src=f.image;q('seek').value=frame;q('status').textContent=`${c.clip_id} · 原始帧 ${frame}/${c.frames-1} · ${f.time.toFixed(4)} 秒`;}
for(const [i,c] of clips.entries()){let o=document.createElement('option');o.value=i;o.textContent=`${c.assignment}份 · ${c.clip_id}`;q('select').append(o);}q('select').onchange=e=>{active=Number(e.target.value);choose();};q('seek').oninput=e=>{frame=Number(e.target.value);paint();};q('prev').onclick=()=>{frame--;paint();};q('next').onclick=()=>{frame++;paint();};document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft'){frame--;paint();e.preventDefault();}if(e.key==='ArrowRight'){frame++;paint();e.preventDefault();}});choose();
</script></html>'''
    html=html.replace('__DATA__',json.dumps(clips,ensure_ascii=False).replace('</','<\\/'))
    (EXP/'复核查看.html').write_text(html,encoding='utf-8',newline='\n')
    print('Read-only viewer built for 4 reviewed clips; all frame paths present')


if __name__=='__main__':main()
