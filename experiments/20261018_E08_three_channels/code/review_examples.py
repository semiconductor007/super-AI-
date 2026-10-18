"""Render fixed gain/loss examples from actual frame and same-frame raw heatmaps."""
import argparse,importlib.util,json,pathlib
import av,numpy as np
from PIL import Image,ImageDraw
from analyze_channels import targets,read,save


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);manifest=read(a.manifest);by_id={v['video_id']:v for v in manifest['videos']}
    errors=read((a.diagnosis or a.fusion)/'error_breakdown.json')['examples']
    choices=[]
    for vid,kind in [('04_001','gain'),('00_001','loss'),('08_001','loss'),('16_001','loss')]:
        choices.append(next(r for r in errors if r['video_id']==vid and r['type']==kind))
    spec=importlib.util.spec_from_file_location('fusion',a.module);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sheet=Image.new('RGB',(1200,4*250),'white');records=[]
    for i,row in enumerate(choices):
        video=by_id[row['video_id']];fid=row['frame_id'];truth,unused=targets(video);gt=truth[fid]
        with av.open(video['video']) as container:
            image=next(frame for f,frame in enumerate(container.decode(video=0)) if f==fid)
            rgb=image.to_ndarray(format='rgb24')
        h,w=rgb.shape[:2];gx,gy=gt*np.array([w/512,h/288]);radius=50
        left=max(0,int(gx)-radius);top=max(0,int(gy)-radius);right=min(w,left+100);bottom=min(h,top+100)
        photo=Image.fromarray(rgb).crop((left,top,right,bottom)).resize((220,220));draw=ImageDraw.Draw(photo)
        x=(gx-left)*220/(right-left);y=(gy-top)*220/(bottom-top);draw.ellipse((x-5,y-5,x+5,y+5),outline='lime',width=2)
        sheet.paste(photo,(0,i*250+30));ImageDraw.Draw(sheet).text((3,i*250+2),f"{row['video_id']} f{fid} {row['type']} / GT green",fill='black')
        heat=np.load(a.capture/row['video_id']/'heatmaps.npy',mmap_mode='r');n=len(heat);windows={end:heat[end] for end in range(max(0,fid),min(n,fid+3))}
        fused,sources=module.same_frame_heat(windows,fid);maps=[]
        for channel in range(3):
            end=fid+2-channel;maps.append((f'ch{channel} end{end}',heat[end,channel] if 0<=end<n else None))
        maps.append(('mean',fused))
        for j,(label,q) in enumerate(maps):
            panel=Image.new('RGB',(220,220),'black')
            if q is not None:
                values=np.clip(q*255,0,255).astype(np.uint8);color=np.stack([values,values,values],axis=-1)
                im=Image.fromarray(color).resize((w,h)).crop((left,top,right,bottom)).resize((220,220));panel.paste(im)
                d=ImageDraw.Draw(panel);d.ellipse((x-5,y-5,x+5,y+5),outline='lime',width=2)
                label+=f' peak{q.max():.3f}'
            sheet.paste(panel,((j+1)*240,i*250+30));ImageDraw.Draw(sheet).text(((j+1)*240,i*250+2),label,fill='black')
        records.append({**row,'sources_used_by_mean':sources,'image_marker':'Original ball bbox center, not touch-table coordinate',
                        'raw_heat_file':str(a.capture/row['video_id']/'heatmaps.npy'),'selected_after_results_for_explanation':True})
    sheet.save(a.output/'gain_loss_review.png');save(a.output/'examples.json',records)
    print('Rendered four actual-frame/raw-heat gain/loss examples')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','capture','fusion','module','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--diagnosis',type=pathlib.Path)
    main(p.parse_args())
