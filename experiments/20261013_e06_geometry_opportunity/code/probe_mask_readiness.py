"""Actual CPU segmentation geometry observations; no ball inference/event scoring."""
import hashlib,importlib.util,json,time,traceback
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def main():
    out=EXP/'runs/mask_readiness_v1';out.mkdir(exist_ok=False)
    status=dict(status='running',started_at=now(),exit_code=None,model_forwards=0,training_runs=0,server_access=False,full_ball_inference=False)
    dump(out/'run_status.json',status);log=[]
    try:
        frozen=load(EXP/'analysis/regions_frozen.json');assert sha(EXP/'analysis/image_regions.json')==frozen['regions_sha256']
        proto=load(EXP/'protocol_mask_readiness.json');regions=load(EXP/'analysis/image_regions.json')
        identities=load(EXP/'runs/image_only_v1/input_identity.json')
        src=ROOT/'experiments/20261013_e06_v003_surface/versions/v003/participant/pingpang/participant/e06_v003/segmenter.py'
        spec=importlib.util.spec_from_file_location('segmenter',src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        model=ROOT/'experiments/20261013_e06_segmentation_probe/runs/onnx_v1/table_surface.onnx';segmenter=mod.Segmenter(model,providers=['CPUExecutionProvider'])
        records=[];unions={}
        for row in identities['videos']:
            vid=row['video_id'];video=EXP/f'runs/image_only_v1/{vid}.mp4';assert sha(video)==row['video_sha256']
            ps=[np.asarray(p,np.float32)*[640/640,320/360] for p in regions['videos'][vid]['polygons']]
            if len(ps)==1:indices=[0]*5
            elif len(ps)==5:indices=list(range(5))
            elif len(ps)==3:indices=[0,0,0,1,2]
            elif len(ps)==2:indices=[0,0,0,0,1]
            else:raise ValueError('Unexpected reference count')
            targets={fid:ps[indices[i]].astype(np.float32) for i,fid in enumerate(row['frames'])}
            cap=cv2.VideoCapture(str(video));fid=-1;hulls=[];reference_union=np.zeros((320,640),np.uint8)
            sheet=Image.new('RGB',(1920,780),'#202020');draw=ImageDraw.Draw(sheet)
            while True:
                ok,bgr=cap.read()
                if not ok:break
                fid+=1
                if fid not in targets:continue
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);t=time.perf_counter();p=segmenter.probability(rgb);elapsed=time.perf_counter()-t
                status['model_forwards']+=1;np.save(out/f'{vid}_f{fid}_probability.npy',p)
                mask=(p>proto['mask_threshold']).astype(np.uint8)
                count,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
                proposed=np.zeros_like(mask);hull=None
                if count>1:
                    largest=int(stats[1:,cv2.CC_STAT_AREA].max());ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=largest*proto['component_relative_area']]
                    ys,xs=np.nonzero(np.isin(labels,ids));hull=cv2.convexHull(np.column_stack([xs,ys]).astype(np.float32)).reshape(-1,2)
                    cv2.fillConvexPoly(proposed,np.rint(hull).astype(np.int32),1);hulls.append(hull)
                ref=np.zeros_like(mask);cv2.fillConvexPoly(ref,np.rint(targets[fid]).astype(np.int32),1);reference_union|=ref
                # Conservative isotropic5.9 model px margin represents20 originalpx.
                boundary_band=20*320/1080
                ref_inside=cv2.distanceTransform(ref,cv2.DIST_L2,3)>boundary_band
                possible=cv2.distanceTransform(1-proposed,cv2.DIST_L2,3)<=boundary_band if hull is not None else proposed>0
                core_count=int(ref_inside.sum());miss=int((ref_inside&~possible).sum());outside=int((possible&(ref==0)).sum())
                rec=dict(video_id=vid,frame_id=fid,inference_seconds=elapsed,mask_pixels=int(mask.sum()),hull=None if hull is None else hull.tolist(),
                    reference_core_pixels=core_count,core_uncovered_pixels=miss,core_uncovered_fraction=miss/max(core_count,1),
                    possible_outside_reference_pixels=outside,reference_pixels=int(ref.sum()),
                    interpretation='engineering boundary-reference coverage, not contact score or formal completeness')
                records.append(rec)
                i=row['frames'].index(fid);im=Image.fromarray(rgb).resize((640,360));dr=ImageDraw.Draw(im)
                dr.line([tuple(q*[1,360/320]) for q in targets[fid]]+[tuple(targets[fid][0]*[1,360/320])],fill='yellow',width=2)
                if hull is not None:dr.line([tuple(q*[1,360/320]) for q in hull]+[tuple(hull[0]*[1,360/320])],fill='#00ffff',width=2)
                x=i%3*640;y=i//3*390;sheet.paste(im,(x,y+30));draw.text((x+5,y+5),f'{vid} f{fid} missed reference core={miss}/{core_count}',fill='white')
            cap.release();sheet.save(out/f'{vid}_mask_sheet.png')
            if hulls:
                union=cv2.convexHull(np.concatenate(hulls)).reshape(-1,2);u=np.zeros((320,640),np.uint8);cv2.fillConvexPoly(u,np.rint(union).astype(np.int32),1)
                poss=cv2.distanceTransform(1-u,cv2.DIST_L2,3)<=20*320/1080
                core=cv2.distanceTransform(reference_union,cv2.DIST_L2,3)>20*320/1080
                unions[vid]=dict(region=union.tolist(),reference_core_pixels=int(core.sum()),core_uncovered_pixels=int((core&~poss).sum()),
                    core_uncovered_fraction=float((core&~poss).sum()/max(core.sum(),1)),proposal_only=True)
            else:unions[vid]=dict(region=None,proposal_only=True)
            line=f'{vid}: {status["model_forwards"]}/75 CPU calls complete';print(line,flush=True);log.append(line)
            dump(out/'run_status.json',status)
        dump(out/'results.json',dict(frames=records,sampled_unions=unions,protocol_sha256=sha(EXP/'protocol_mask_readiness.json'),model_sha256=sha(model),loader_sha256=sha(src),reference_sha256=sha(EXP/'analysis/image_regions.json')))
        status.update(status='ok',exit_code=0,finished_at=now(),videos=len(unions),qualification='proposals not approved for event deletion')
        dump(out/'run_status.json',status);(out/'exit_code.txt').write_text('0\n',encoding='utf8')
        print('Model geometry probe completed:',status['model_forwards'],flush=True)
    except Exception:
        log.append(traceback.format_exc());status.update(status='failed',exit_code=1,finished_at=now());dump(out/'run_status.json',status);(out/'exit_code.txt').write_text('1\n',encoding='utf8');raise
    finally:(out/'run.log').write_text('\n'.join(log)+'\n',encoding='utf8')
if __name__=='__main__':main()
