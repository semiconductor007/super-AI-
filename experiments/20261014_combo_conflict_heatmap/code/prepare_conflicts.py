"""Hash-verified conflict evidence; public labels are offline diagnostics only."""
import argparse
import hashlib
import html
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def near(p,g): return abs(p['frame_id']-g['frame_id'])<=1 and math.hypot(p['x']-g['x'],p['y']-g['y'])<=50
def key(p): return tuple(p[k] for k in ('frame_id','x','y'))
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--video-zip',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists()
    root=a.workspace;parent=root/'experiments/20261013_e03_e06_combo';run=parent/'runs/full_v001'
    for rel,h in read(run/'received_identity.json').items():assert sha(run/rel)==h,rel
    public=parent/'versions/v001/participant/pingpang/public_data'
    manifest=read(public/'manifest.json')['videos'];inputs=read(parent/'server_input_manifest.json')['files']
    assert sha(public/'manifest.json')==inputs['manifest.json']
    assert sha(public/'gt_public.jsonl')==inputs['gt_public.jsonl']
    gt=[dict(json.loads(s),line=i) for i,s in enumerate((public/'gt_public.jsonl').read_text(encoding='utf-8').splitlines(),1) if s.strip()]
    report=read(run/'Combo_v001/public_score.json')
    opportunity=read(root/'experiments/20261014_heatmap_combo_audit/analysis/fixed_event_opportunity_v003.json')
    preds=[dict(json.loads(s),line=i) for i,s in enumerate((run/'Combo_v001/predictions.jsonl').read_text(encoding='utf-8').splitlines(),1) if s.strip()]
    cases=[]; tracks={};all_candidates=[]; source_receipt=[]
    for m in manifest:
        vid=m['video_id'];d=read(run/'Combo_v001/diagnostics'/f'{vid}_events.json')
        tracks[vid]=d['e03']['centers']
        pv=next(v for v in report['per_video'] if v['video_id']==vid)
        matched={v['prediction_line'] for v in pv['matches']}
        valid=[g for g in gt if g['video_id']==vid and g['valid']]
        ignored=[g for g in gt if g['video_id']==vid and not g['valid']]
        final=[p for p in preds if p['video_id']==vid]
        for candidate in d['e03']['candidates']:
            blockers=[]
            for source,events in [('B0',d['baseline_events']),('earlier_addition',[p for p in d['additions'] if p['frame_id']<candidate['frame_id']])]:
                for b in events:
                    if abs(b['frame_id']-candidate['frame_id'])>=10:continue
                    retained=[p for p in final if key(p)==key(b)]
                    center=next((p for p in d['e03']['centers'] if p['frame_id']==b['frame_id']),None)
                    blockers.append(dict(source=source,**b,r_score=None if center is None else center['score'],
                                         retained=bool(retained),matched=any(p['line'] in matched for p in retained)))
            rec=dict(video_id=vid,angle=m['angle'],candidate=candidate,blockers=blockers,
                     valid_gt_lines=[g['line'] for g in valid if near(candidate,g)],
                     ignored_nearby=any(near(candidate,g) for g in ignored),
                     retained=any(key(candidate)==key(p) for p in final),physical_class='unknown')
            all_candidates.append(rec)
        for c in opportunity['fn_cases']:
            if c['video_id']!=vid or c['evidence_category']!='matching_r_peak_not_admitted':continue
            selected=[p for p in all_candidates if p['video_id']==vid and c['gt_line'] in p['valid_gt_lines']]
            cases.append(dict(id=f"miss_{vid}_{c['gt_frame']}",category='受阻候选',video_id=vid,angle=m['angle'],
                              target_frame=c['gt_frame'],gt=next(g for g in valid if g['line']==c['gt_line']),
                              candidates=selected,physical_class='unknown'))
        for p in final:
            if p['line'] not in matched and p['line'] not in pv['fp_prediction_lines']:continue
            category='正确匹配对照' if p['line'] in matched else '未匹配输出对照'
            cases.append(dict(id=f"out_{vid}_{p['frame_id']}",category=category,video_id=vid,angle=m['angle'],
                              target_frame=p['frame_id'],output=p,physical_class='unknown'))
    for rec in all_candidates:
        if rec['blockers'] and not rec['valid_gt_lines'] and not rec['ignored_nearby']:
            cases.append(dict(id=f"blocked_control_{rec['video_id']}_{rec['candidate']['frame_id']}",category='未匹配受阻对照',
                              video_id=rec['video_id'],angle=rec['angle'],target_frame=rec['candidate']['frame_id'],
                              candidates=[rec],physical_class='unknown'))
    assert sum(c['category']=='受阻候选' for c in cases)==17
    assert sum(c['category']=='正确匹配对照' for c in cases)==67
    assert sum(c['category']=='未匹配输出对照' for c in cases)==38
    # Render all 17 target cases plus a fixed temporal spread of controls.
    render_ids={c['id'] for c in cases if c['category']=='受阻候选'}
    for cat in ['正确匹配对照','未匹配输出对照','未匹配受阻对照']:
        for angle in ['0度','45度','90度']:
            subset=[c for c in cases if c['category']==cat and c['angle']==angle]
            if subset:
                for i in sorted({0,len(subset)//2,len(subset)-1}):render_ids.add(subset[i]['id'])
    a.output.mkdir(parents=True);(a.output/'images').mkdir()
    import cv2
    import numpy as np
    with zipfile.ZipFile(a.video_zip) as z, tempfile.TemporaryDirectory(prefix='combo-conflict-videos-') as temp:
        for m in manifest:
            vid=m['video_id'];selected=[c for c in cases if c['video_id']==vid and c['id'] in render_ids]
            if not selected:continue
            raw=z.read('public_data/'+m['path']);assert hashlib.sha256(raw).hexdigest()==inputs[m['path']]
            path=Path(temp)/f'{vid}.mp4';path.write_bytes(raw)
            desired=set()
            for c in selected:
                focus={c['target_frame']}
                for rec in c.get('candidates',[]):
                    focus.add(rec['candidate']['frame_id']);focus.update(b['frame_id'] for b in rec['blockers'])
                lo=max(0,min(focus)-4);hi=min(m['n_frames']-1,max(focus)+4)
                close={f for center in focus for f in range(max(lo,center-2),min(hi,center+2)+1)}
                c['frames']=sorted(set(range(lo,hi+1,2))|close|{hi})
                desired.update(c['frames'])
            frames={};cap=cv2.VideoCapture(str(path));fid=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                assert frame.shape==(m['height'],m['width'],3)
                if fid in desired:frames[fid]=frame.copy()
                fid+=1
            cap.release();assert fid==m['n_frames'];assert desired<=frames.keys()
            source_receipt.append(dict(video_id=vid,sha256=inputs[m['path']],frames_decoded=fid,decoder='OpenCV CPU for visual review only'))
            for c in selected:
                ids=c['frames'];cols=4;rows=math.ceil(len(ids)/cols)
                canvas=np.full((rows*465,cols*480,3),24,np.uint8)
                # Keep a fixed crop around the focal candidate through time.
                focal=next((p for p in tracks[vid] if p['frame_id']==c['target_frame'] and 'x' in p),None)
                focal=focal or c.get('gt') or c.get('output') or c['candidates'][0]['candidate']
                cx,cy=int(focal['x']),int(focal['y'])
                x0=min(max(cx-160,0),m['width']-320);y0=min(max(cy-90,0),m['height']-180)
                for j,f in enumerate(ids):
                    row,col=divmod(j,cols);x,y=col*480,row*465
                    frame=frames[f].copy()
                    p=next((p for p in tracks[vid] if p['frame_id']==f and 'x' in p),None)
                    if p:cv2.drawMarker(frame,(round(p['x']),round(p['y'])),(40,40,255),cv2.MARKER_CROSS,12,1)
                    if c.get('gt') and f==c['gt']['frame_id']:
                        g=c['gt'];cv2.drawMarker(frame,(round(g['x']),round(g['y'])),(20,240,20),cv2.MARKER_CROSS,14,1)
                    thumb=cv2.resize(frame,(240,135));crop=cv2.resize(frames[f][y0:y0+180,x0:x0+320],(480,270))
                    canvas[y+25:y+160,x:x+240]=thumb
                    canvas[y+170:y+440,x:x+480]=crop
                    cv2.putText(canvas,f'{vid} f={f}'+(' TARGET' if f==c['target_frame'] else ''),(x+5,y+17),cv2.FONT_HERSHEY_SIMPLEX,.48,(220,220,220),1)
                    if f==c['target_frame']:cv2.rectangle(canvas,(x,y),(x+479,y+459),(0,220,255),2)
                name='images/'+c['id']+'.jpg';assert cv2.imwrite(str(a.output/name),canvas,[cv2.IMWRITE_JPEG_QUALITY,91])
                c['image']=name;c['crop_xywh']=[x0,y0,320,180]
    summary=dict(categories=dict(Counter(c['category'] for c in cases)),rendered_cases=len(render_ids),
                 raw_candidates=len(all_candidates),physical_labels_added=0,formal_predictions_written=False,
                 raw_received_hashes_verified=47,selected_capture_ids=['v000001','v000085','v000106','v000117'])
    payload=dict(summary=summary,cases=cases,tracks=tracks,candidates=all_candidates)
    write(a.output/'cases.json',payload);write(a.output/'image_receipt.json',source_receipt)
    embedded=json.dumps(payload,ensure_ascii=False).replace('</',r'<\/')
    page=r'''<!doctype html><meta charset="utf-8"><title>组合版冲突复核</title>
<style>body{font:16px system-ui;background:#f6f7f9;color:#222;margin:24px}select{padding:8px}img{width:100%;max-width:1500px}pre{white-space:pre-wrap}svg{width:100%;height:190px;background:white}details{margin:16px 0}button{padding:8px;margin:8px}</style>
<h1>组合版冲突复核</h1><p>用于已参与开发的公开数据诊断。上方总览：红十字=模型计分中心、绿十字=公开GT；黄框=目标帧。下方放大图不加十字，保留球的原始外观。关键帧前后2帧逐帧展示。OpenCV画面用于目视复核，与官方GPU解码可能有微小差别。物理类别全部保留未知。</p>
<select id="cat"></select> <select id="case"></select><button id="prev">上一例</button><button id="next">下一例</button><p id="info"></p><div id="plots"></div><img id="image"><details><summary>候选与阻挡细节</summary><pre id="detail"></pre></details>
<script>const D=DATA;const ca=document.getElementById('cat'),se=document.getElementById('case');
for(const k of Object.keys(D.summary.categories)){const o=document.createElement('option');o.textContent=k;ca.append(o)}
function plot(points,key,title,start,end){let p=points.filter(v=>v.frame_id>=start&&v.frame_id<=end&&Number.isFinite(v[key]));if(!p.length)return '';let lo=Math.min(...p.map(v=>v[key])),hi=Math.max(...p.map(v=>v[key]));if(hi===lo)hi=lo+1;let xy=v=>[40+(v.frame_id-start)/(end-start||1)*900,160-(v[key]-lo)/(hi-lo)*130];let svg=`<svg viewBox="0 0 980 190"><text x="10" y="18">${title} (${lo.toFixed(1)} … ${hi.toFixed(1)})</text>`;for(let i=0;i<p.length;i++){let [x,y]=xy(p[i]);if(i&&p[i].frame_id-p[i-1].frame_id<=2){let [u,v]=xy(p[i-1]);svg+=`<line x1="${u}" y1="${v}" x2="${x}" y2="${y}" stroke="#4685bd"/>`}svg+=`<circle cx="${x}" cy="${y}" r="3" fill="#4685bd"><title>帧${p[i].frame_id}：${p[i][key]}</title></circle>`}return svg+`<text x="40" y="184">帧 ${start}</text><text x="880" y="184">${end}</text></svg>`}
function show(){let c=D.cases.find(v=>v.id===se.value),f=c.target_frame;document.getElementById('info').textContent=`${c.video_id} · ${c.angle} · 帧${f} · ${c.category}`;let fs=c.frames||[Math.max(0,f-12),f+12];document.getElementById('plots').innerHTML=['x','y','score'].map(k=>plot(D.tracks[c.video_id],k,k==='score'?'R变化分数':k,Math.min(...fs),Math.max(...fs))).join('');let im=document.getElementById('image');im.hidden=!c.image;if(c.image)im.src=c.image;document.getElementById('detail').textContent=JSON.stringify(c,null,2)+(c.image?'':'\n此对照只保存数值；目视抽样见同类别其他条目。')}
function list(){se.innerHTML='';for(const c of D.cases.filter(v=>v.category===ca.value)){const o=document.createElement('option');o.value=c.id;o.textContent=`${c.video_id} 帧${c.target_frame}${c.image?' · 有画面':''}`;se.append(o)}show()}ca.onchange=list;se.onchange=show;document.getElementById('prev').onclick=()=>{se.selectedIndex=Math.max(0,se.selectedIndex-1);show()};document.getElementById('next').onclick=()=>{se.selectedIndex=Math.min(se.options.length-1,se.selectedIndex+1);show()};list();</script>'''.replace('DATA',embedded,1)
    (a.output/'冲突复核.html').write_text(page,encoding='utf-8',newline='\n')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
