"""Two-case CPU-only sequential media extraction for coordinate visual review.

No inference, annotation updates, GT modification, or conclusions about correctness.
Unmarked frames/crops are preserved separately from an explicitly annotated copy.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
from PIL import Image, ImageDraw, ImageFont

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
OUT=EXP/'runs/coordinate_check_v001/review_images'
REPORT=EXP/'analysis/coordinate_check_v001.json'
VIDEOS=ROOT/'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json'
MEDIA=ROOT/'experiments/20261102_research_foundation/cache/native121'
CASES={'07_006:gap:116:121':118,'23_005:gap:15:18':17}

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def font(size):
    p=Path('C:/Windows/Fonts/segoeui.ttf')
    return ImageFont.truetype(str(p),size) if p.is_file() else ImageFont.load_default()

def save_image(image,path):
    if path.exists():raise FileExistsError(path)
    image.save(path)
    return dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),width=image.width,height=image.height)

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    report=read(REPORT);metadata={v['clip_id']:v for v in read(VIDEOS)['clips']}
    selected={r['candidate_id']:r for r in report['details'] if r['candidate_id'] in CASES}
    assert set(selected)==set(CASES)
    manifest=dict(started_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(Path(__file__)),
        input_report_sha256=sha(REPORT),videos_metadata_sha256=sha(VIDEOS),
        decoding='OpenCV CPU sequential read from zero-based native frame0; no seek, no FPS resampling.',
        pts='Labels use frozen native per-frame PTS after exact media SHA identity check.',
        crop_resizing='2x nearest neighbor for display only; original frames and unscaled crops separately saved.',
        correctness_conclusion=None,model_forwards=0,new_annotations=0,gt_changes=0,cases=[])
    for candidate_id,center in CASES.items():
        row=selected[candidate_id];vid=row['video_id'];meta=metadata[vid]
        assert row['native_frame']==center
        path=MEDIA/meta['path'];assert path.is_relative_to(MEDIA) and sha(path)==meta['media_sha256']
        frames=list(range(center-4,center+5));assert frames[0]>=0 and frames[-1]<meta['frame_count']
        target=OUT/vid;target.mkdir()
        cap=cv2.VideoCapture(str(path));assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==meta['frame_count']
        images={}
        try:
            for f in range(frames[-1]+1):
                ok,frame=cap.read();assert ok,(vid,f)
                if f in frames:
                    assert frame.shape[:2]==(meta['height'],meta['width'])
                    images[f]=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        finally:cap.release()
        assert set(images)==set(frames)
        fit=row['output_xy'];position=row['original_annotation']['position'];box=position['uncertainty_xyxy']
        roi=[max(0,math.floor(min(box[0],fit[0])-100)),max(0,math.floor(min(box[1],fit[1])-100)),
             min(meta['width'],math.ceil(max(box[2],fit[0])+100)),min(meta['height'],math.ceil(max(box[3],fit[1])+100))]
        raw_assets=[];crops={}
        for f in frames:
            crops[f]=images[f].crop(tuple(roi))
            raw_assets.append(dict(native_frame=f,pts_seconds=meta['pts_seconds'][f],
                original_frame=save_image(images[f],target/f'frame_{f:04d}_original.png'),
                original_crop=save_image(crops[f],target/f'frame_{f:04d}_crop_original.png')))
        # Compact full-frame context, with labels and borders outside image data.
        cellw,cellh=426,240;pad=10;labelh=33;head=54
        overview=Image.new('RGB',(3*cellw+4*pad,head+3*(cellh+labelh+pad)+pad),(242,245,248))
        draw=ImageDraw.Draw(overview)
        draw.text((pad,8),f'{vid} | native frames {frames[0]}-{frames[-1]} | chronological, raw pixels',font=font(23),fill=(20,30,45))
        for k,f in enumerate(frames):
            x=pad+(k%3)*(cellw+pad);y=head+(k//3)*(cellh+labelh+pad)
            draw.text((x,y),f'Frame {f} | PTS {meta["pts_seconds"][f]:.6f}s'+(' | emitted frame' if f==center else ''),font=font(18),fill=(20,30,45))
            overview.paste(images[f].resize((cellw,cellh),Image.Resampling.LANCZOS),(x,y+labelh))
            if f==center:draw.rectangle((x-2,y+labelh-2,x+cellw+1,y+labelh+cellh+1),outline=(190,35,35),width=2)
        overview_asset=save_image(overview,OUT/f'{vid}_overview.png')
        # Nine unmarked enlarged crops; final row contrasts exact center pixels
        # with one marked copy. Marked coordinates are not presented as GT.
        w,h=crops[center].size;cw,ch=2*w,2*h;lh=34;title=90;gap=12
        sheet=Image.new('RGB',(3*cw+4*gap,title+4*(ch+lh+gap)+gap),(244,247,250));d=ImageDraw.Draw(sheet)
        d.text((gap,8),f'{vid} | raw sequence crops, ROI xyxy={roi}; nearest-neighbor 2x',font=font(24),fill=(20,30,45))
        d.text((gap,43),'Top 9 panels are UNMARKED. Bottom center is a separate reference overlay; neither marker is precise GT.',font=font(21),fill=(20,30,45))
        for k,f in enumerate(frames):
            x=gap+(k%3)*(cw+gap);y=title+(k//3)*(ch+lh+gap)
            d.text((x,y),f'Frame {f} | PTS {meta["pts_seconds"][f]:.6f}s',font=font(22),fill=(20,30,45))
            sheet.paste(crops[f].resize((cw,ch),Image.Resampling.NEAREST),(x,y+lh))
        y=title+3*(ch+lh+gap)
        d.text((gap,y),f'Frame {center} | RAW REFERENCE',font=font(22),fill=(20,30,45))
        sheet.paste(crops[center].resize((cw,ch),Image.Resampling.NEAREST),(gap,y+lh))
        marked=crops[center].resize((cw,ch),Image.Resampling.NEAREST);md=ImageDraw.Draw(marked)
        def loc(pt):return (2*(pt[0]-roi[0]),2*(pt[1]-roi[1]))
        b0=loc(box[:2]);b1=loc(box[2:]);md.rectangle((*b0,*b1),outline=(0,215,255),width=3)
        ex,ey=loc([position['x_estimate'],position['y_estimate']]);md.line((ex-9,ey,ex+9,ey),fill=(0,215,255),width=3);md.line((ex,ey-9,ex,ey+9),fill=(0,215,255),width=3)
        fx,fy=loc(fit);md.ellipse((fx-11,fy-11,fx+11,fy+11),outline=(255,70,30),width=3)
        mx=2*gap+cw;d.text((mx,y),f'Frame {center} | REFERENCE OVERLAY',font=font(22),fill=(20,30,45));sheet.paste(marked,(mx,y+lh))
        tx=3*gap+2*cw;ty=y+lh+8
        for line,color in [
            ('Orange ring: fitted contact XY',(220,65,25)),
            (f'({fit[0]:.2f}, {fit[1]:.2f})',(20,30,45)),
            (f'at continuous tau={row["tau_seconds"]:.6f}s',(20,30,45)),
            ('Cyan box: original approximate region',(0,130,170)),
            ('Cyan cross: original estimated point',(0,130,170)),
            ('Neither is a precise spatial ground truth.',(20,30,45)),
            ('Overlay shown on nearest emitted frame.',(20,30,45)),
            (f'Label interval: {row["original_annotation"]["frame_interval"]}',(20,30,45)),
            (f'Local support: L={row["fit_gap"]["left_frame"]}, R={row["fit_gap"]["right_frame"]}',(20,30,45))]:
            d.text((tx,ty),line,font=font(21),fill=color);ty+=34
        crop_asset=save_image(sheet,OUT/f'{vid}_crop_sequence_and_reference.png')
        manifest['cases'].append(dict(candidate_id=candidate_id,video_id=vid,source_video=path.relative_to(ROOT).as_posix(),
            source_media_sha256=meta['media_sha256'],source_width=meta['width'],source_height=meta['height'],
            source_frame_count=meta['frame_count'],sequential_frames_decoded=frames[-1]+1,
            emitted_native_frame=center,emitted_pts_seconds=meta['pts_seconds'][center],fitted_tau_seconds=row['tau_seconds'],
            fitted_xy=fit,original_estimate=position,crop_roi_xyxy=roi,
            overview=overview_asset,crop_review=crop_asset,raw_frames=raw_assets))
    manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start,completed=True)
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(manifest=str(OUT/'manifest.json'),completed=True,wall_seconds=manifest['wall_seconds'],
        images=[r[k]['path'] for r in manifest['cases'] for k in ('overview','crop_review')]),ensure_ascii=True))

if __name__=='__main__':main()
