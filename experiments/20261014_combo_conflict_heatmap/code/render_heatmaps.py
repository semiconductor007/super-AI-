"""Fixed raw RGB / real heat / threshold mask panels for local inspection."""
import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
import cv2
import numpy as np

CASES={'v000001':[66],'v000085':[16],'v000106':[120,131],'v000117':[88,89,111,122]}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    parent=a.workspace/'experiments/20261013_e03_e06_combo'
    public=parent/'versions/v001/participant/pingpang/public_data'
    manifest=read(public/'manifest.json')['videos'];gt=rows(public/'gt_public.jsonl')
    lock=read(parent/'server_input_manifest.json')['files'];receipt=[]
    zpath=a.workspace/'官方乒乓球数据_20261011/02_官方原版公开验证集_15段.zip'
    with zipfile.ZipFile(zpath) as z,tempfile.TemporaryDirectory(prefix='real-heat-review-') as temp:
        for vid,targets in CASES.items():
            m=next(v for v in manifest if v['video_id']==vid);raw=z.read('public_data/'+m['path'])
            assert hashlib.sha256(raw).hexdigest()==lock[m['path']]
            path=Path(temp)/f'{vid}.mp4';path.write_bytes(raw)
            data=rows(a.capture/vid/'diagnostics.jsonl')
            wanted={f for target in targets for f in range(target-2,target+3)}
            frames={};cap=cv2.VideoCapture(str(path));fid=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                if fid in wanted:frames[fid]=frame
                fid+=1
            cap.release();assert fid==m['n_frames'];assert wanted<=frames.keys()
            for target in targets:
                center=data[target+1]['official_detection']
                assert center is not None
                cx,cy=int(center['x']),int(center['y'])
                # Crop in heat-grid units so RGB and heat use identical bounds.
                x0=max(0,min(512-96,round(cx*512/m['width'])-48))
                y0=max(0,min(288-48,round(cy*288/m['height'])-24))
                canvas=np.full((5*270,3*480,3),24,np.uint8);stats=[]
                for j,f in enumerate(range(target-2,target+3)):
                    r=data[f+1];heat=np.load(a.capture/vid/f'heatmaps/input_{f+1:06d}.npy',allow_pickle=False)
                    x=int(x0*m['width']/512);y=int(y0*m['height']/288)
                    w=int(96*m['width']/512);h=int(48*m['height']/288)
                    rgb=cv2.resize(frames[f][y:y+h,x:x+w],(480,240))
                    tile=np.clip(heat[y0:y0+48,x0:x0+96],0,1)
                    hm=cv2.applyColorMap((tile*255).astype(np.uint8),cv2.COLORMAP_TURBO)
                    hm=cv2.resize(hm,(480,240),interpolation=cv2.INTER_NEAREST)
                    mask=cv2.resize(((tile>.7)*255).astype(np.uint8),(480,240),interpolation=cv2.INTER_NEAREST)
                    mask=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
                    def mark(point,color):
                        px=(point['x']*512/m['width']-x0)*5;py=(point['y']*288/m['height']-y0)*5
                        if 0<=px<480 and 0<=py<240:cv2.drawMarker(hm,(round(px),round(py)),color,cv2.MARKER_CROSS,9,1)
                    if r['official_detection']:mark(r['official_detection'],(0,0,255))
                    stat=dict(video_id=vid,observed_frame=f,component_count=r['component_count'],
                              detection=r['official_detection'])
                    if r['component_count']==1:
                        c=r['components'][0]
                        mark(dict(x=c['orig_endpoint_min_x'],y=c['orig_endpoint_min_y']),(255,150,0))
                        mark(dict(x=c['orig_endpoint_max_x'],y=c['orig_endpoint_max_y']),(0,150,255))
                        stat.update(principal_ratio=c['principal_ratio'],span=c['projection_max']-c['projection_min'])
                    for g in gt:
                        if g['valid'] and g['video_id']==vid and g['frame_id']==f:mark(g,(0,255,0))
                    canvas[j*270+30:j*270+270,:480]=rgb
                    canvas[j*270+30:j*270+270,480:960]=hm
                    canvas[j*270+30:j*270+270,960:1440]=mask
                    conf=None if not r['official_detection'] else r['official_detection']['conf']
                    text=f'{vid} frame {f}: RGB | ch1 conf={conf} | heat>0.7, components={r["component_count"]}'
                    cv2.putText(canvas,text,(8,j*270+20),cv2.FONT_HERSHEY_SIMPLEX,.45,(220,220,220),1)
                    stats.append(stat)
                name=f'{vid}_f{target}.png';assert cv2.imwrite(str(a.output/name),canvas)
                receipt.append(dict(video_id=vid,target_frame=target,image=name,stats=stats,
                    colors='red=center, blue=projection-min end, orange=projection-max end, green=GT on its exact frame',
                    endpoint_direction_is_temporal=False,RGB_decoder='OpenCV CPU, not byte-equal proof of NVDEC'))
    (a.output/'panels.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('rendered',len(receipt),'fixed panels')

if __name__=='__main__':main()
