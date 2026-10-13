"""Fixed local audit. No trained-model calls, runtime edits, or event GT."""
import argparse
from collections import Counter
from datetime import datetime,timezone,timedelta
import hashlib,importlib.util,json
from pathlib import Path
import sys,traceback
import cv2
import numpy as np
from PIL import Image,ImageDraw

load=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.now(timezone(timedelta(hours=8))).isoformat()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);args=ap.parse_args()
    root=args.data_root;exp=Path(__file__).resolve().parents[1]
    run=exp/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),exit_code=None,model_forwards=0,training_runs=0,server_access=False)
    dump(run/'run_status.json',status);logs=[]
    try:
        old=root/'experiments/20261013_e06_v003_surface';version=old/'versions/v003'
        frozen=load(version/'source_manifest.json');verified={}
        for rel,digest in frozen['version_sources'].items():
            p=version/rel;assert sha(p)==digest,str(p);verified[str(p)]=digest
        task=version/'participant/pingpang';sys.path.insert(0,str(task))
        from participant.e06_v003.surface import from_probability
        from participant.e06_v003.geometry_support import ordered,polygon_iou,line_intersection,edge_points,lookup,cross_line_evidence
        cfg=load(task/'participant/e06_v003/config.json')
        assert sha(task/'participant/e06_v003/config.json')=='2147b96243e2ea1b52ec5d73195f0accdb3cc916e894576ef1f64138c6d263a0'

        def inspect_net(q,lines,im):
            gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)
            counts=Counter();photometry=[]
            for line in lines:
                a,b=np.asarray(line[:2],float),np.asarray(line[2:],float)
                for side in (0,1):
                    counts['input_line_side_pairs']+=1
                    left=line_intersection(a,b,q[side],q[(side+1)%4]);right=line_intersection(a,b,q[(side+2)%4],q[(side+3)%4])
                    if left is None or right is None:counts['parallel']+=1;continue
                    p,t,u=left;r,t2,u2=right;lo=cfg['net_center_min_fraction']
                    if not (lo<=u<=1-lo and lo<=u2<=1-lo):counts['outside_middle_side_parameters']+=1;continue
                    length=np.linalg.norm(r-p);coverage=np.linalg.norm(b-a)/max(length,1)
                    if coverage<cfg['net_min_side_coverage'] or not (-.2<=min(t,t2) and max(t,t2)<=1.2):
                        counts['insufficient_segment_span']+=1;continue
                    center=(p+r)/2;direction=(r-p)/max(length,1);normal=np.array([-direction[1],direction[0]])
                    offset=max(5.,min(np.linalg.norm(q[(side+1)%4]-q[side]),np.linalg.norm(q[(side+3)%4]-q[(side+2)%4]))*.16)
                    if not all(cv2.pointPolygonTest(q.astype(np.float32),tuple(map(float,x)),False)>0 for x in (center+normal*offset,center-normal*offset)):
                        counts['side_strips_not_inside']+=1;continue
                    points=edge_points(p,r,70)[7:-7]
                    n1=lookup(gray,points+normal*offset).astype(float);n2=lookup(gray,points-normal*offset).astype(float)
                    dark=float((lookup(gray,points).astype(float)<(n1+n2)/2-cfg['net_dark_delta']).mean())
                    c1=np.median(lookup(lab,points+normal*offset).astype(float),axis=0);c2=np.median(lookup(lab,points-normal*offset).astype(float),axis=0)
                    color=float(np.linalg.norm(c1-c2));accepted=dark>=cfg['net_dark_fraction'] and color<=cfg['max_surface_color_distance']
                    counts['passed_geometry']+=1;counts['accepted' if accepted else 'photometry_rejected']+=1
                    photometry.append(dict(segment=line.tolist(),dark_fraction=dark,color_distance=color,accepted=accepted,side_parameters=[float(u),float(u2)]))
            original=cross_line_evidence(q,lines,gray,lab,cfg)
            assert bool(counts['accepted'])==(original is not None)
            return dict(counts=dict(counts),geometric_candidates=sorted(photometry,key=lambda x:x['dark_fraction'],reverse=True),original_result=original)

        previous=root/'experiments/20261013_e06_segmentation_probe'
        hashes=load(previous/'runs/fixed_images_v3/results.json')['inputs']
        selections=load(root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json')
        images=[]
        for p in selections:
            image=Path(p['local_frame']);assert sha(image)==hashes[str(image)];verified[str(image)]=sha(image)
            images.append((p['video_id'],np.asarray(Image.open(image).convert('RGB'))))
        video=root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'
        assert sha(video)==hashes[str(video)];verified[str(video)]=sha(video)
        cap=cv2.VideoCapture(str(video))
        for f in range(13):ok,bgr=cap.read()
        cap.release();assert ok
        external=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);images.append(('external_half_scene_f12',external))
        past=load(old/'runs/surface_v1/surface_results.json');expected={r['image_id']:r for r in past['cases']}
        rows=[]
        for name,rgb in images:
            pp=previous/'runs/fixed_images_v3/author_uint8'/(name+'_probability.npy')
            assert sha(pp)==expected[name]['probability_sha256'];verified[str(pp)]=sha(pp);prob=np.load(pp)
            result=from_probability(rgb,prob,12 if name.startswith('external') else 0,cfg)
            assert result==expected[name]['result'],name
            mask=(prob>.8).astype(np.uint8);n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
            largest=stats[1:,cv2.CC_STAT_AREA].max();ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=largest*.03]
            ys,xs=np.nonzero(np.isin(labels,ids));hull=cv2.convexHull(np.column_stack((xs,ys)).astype(np.float32))
            eps=.025*cv2.arcLength(hull,True);poly=cv2.approxPolyDP(hull,eps,True)
            short_side=float(min(cv2.minAreaRect(hull)[1]))
            im=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
            lines=cv2.HoughLinesP(cv2.Canny(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),50,130),1,np.pi/180,25,minLineLength=25,maxLineGap=15)
            lines=np.empty((0,4),float) if lines is None else lines.reshape(-1,4).astype(float)
            net=inspect_net(ordered(poly),lines,im) if len(poly)==4 else None
            rows.append(dict(image_id=name,state=result['state'],reason=result['reason'],hull_vertices=len(hull),simplified_vertices=len(poly),
                epsilon_model_px=eps,mask_height_model_px=int(np.ptp(ys)+1),minimum_rectangle_thickness_model_px=short_side,
                epsilon_to_thickness=eps/max(short_side,1e-6),net=net))
        temporal_old=load(old/'runs/temporal_v1/results.json');temporal=[];masks=[];quads=[];cards=[]
        previous_line=np.array(temporal_old['rows'][0]['samples'][0]['coverage_evidence']['net']['detected_segment']).reshape(1,4)
        for fid in (0,12,24):
            image=root/'团队标注_20261003/B_标注包/frames/16__16_001'/f'{fid:06d}.jpg'
            assert sha(image)==temporal_old['inputs'][str(image)];verified[str(image)]=sha(image)
            rgb=np.asarray(Image.open(image).convert('RGB'));im=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
            pp=old/'runs/temporal_v1'/f'train_16_001_{fid}_probability.npy';prob=np.load(pp);verified[str(pp)]=sha(pp)
            result=from_probability(rgb,prob,fid,cfg);assert result==temporal_old['rows'][0]['samples'][fid//12]
            q=np.asarray(result['proposal'],np.float32)/[rgb.shape[1]/640,rgb.shape[0]/320]
            q=q.astype(np.float32);quads.append(q);masks.append(prob>.8)
            lines=cv2.HoughLinesP(cv2.Canny(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),50,130),1,np.pi/180,25,minLineLength=25,maxLineGap=15)
            lines=np.empty((0,4),float) if lines is None else lines.reshape(-1,4).astype(float)
            net=inspect_net(q,lines,im);replayed=inspect_net(q,previous_line,im)
            temporal.append(dict(frame_id=fid,state=result['state'],net=net,previous_frame0_line_replay=replayed))
            panel=Image.fromarray(im);draw=ImageDraw.Draw(panel);points=[tuple(p) for p in q]
            draw.line(points+[points[0]],fill='orange',width=2)
            for p in net['geometric_candidates'][:4]:draw.line(p['segment'],fill='lime' if p['accepted'] else 'red',width=2)
            crop=panel.crop((240,125,420,200)).resize((720,300))
            card=Image.new('RGB',(720,336),'#202020');card.paste(crop,(0,36));ImageDraw.Draw(card).text((8,10),f'16_001 frame {fid}: {result["state"]}; lines green=accepted red=rejected',fill='white');cards.append(card)
        pairs=[]
        for i,j in ((0,1),(0,2),(1,2)):
            pairs.append(dict(frames=[i*12,j*12],mask_iou=float((masks[i]&masks[j]).sum()/(masks[i]|masks[j]).sum()),quad_iou=polygon_iou(quads[i],quads[j])))
        canvas=Image.new('RGB',(720,1008))
        for i,c in enumerate(cards):canvas.paste(c,(0,336*i))
        canvas.save(run/'net_temporal.png')

        # A constructed counterexample, not an observed missed table bounce.
        prior_file=root/'experiments/20261013_e06_official_trial/versions/v001/participant/pingpang/participant/e06_v001/prior.py'
        spec=importlib.util.spec_from_file_location('audit_e06_old_prior',prior_file);prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
        source=load(root/'experiments/20261013_e06_official_audit/analysis/historical_counterexample.json')
        observation=source['table']['observations'][0]
        p=prior.build_prior([observation]*3,1920,1080,25,50,prior.Config());assert p['usable']
        prob=np.load(previous/'runs/fixed_images_v3/author_uint8/external_half_scene_f12_probability.npy')
        ys,xs=np.nonzero((prob>.8)&(np.indices(prob.shape)[1]<int((observation['box'][0]-80)/3)))
        order=np.argsort(xs);idx=order[len(order)//2];point=dict(frame_id=12,x=float(xs[idx]*3),y=float(ys[idx]*1080/320))
        events=[point,dict(frame_id=24,x=1100.,y=620.),dict(frame_id=36,x=50.,y=1000.)]
        old_output,decisions=prior.select(events,p,prior.Config())
        protection=[];new=[]
        for e,d in zip(events,decisions['decisions']):
            x=int(round(e['x']/3));y=int(round(e['y']*320/1080));visible_support=bool(prob[y,x]>.8)
            if d['kept'] or visible_support:new.append(dict(e))
            protection.append(dict(event=e,old_kept=d['kept'],mask_positive=visible_support,new_kept=d['kept'] or visible_support))
        assert point not in old_output and point in new
        assert all(e in new for e in old_output) and all(e in events for e in new)
        binary_checks=0
        for old_bits in range(8):
            for protected_bits in range(8):
                result_bits=old_bits|protected_bits
                assert result_bits&old_bits==old_bits and result_bits<8;binary_checks+=1
        synthetic=dict(observations='three copies of actual right-half observation0; deliberately constructed',
            hypothetical_events=True,not_contact_GT=True,prior=p,decisions=protection,binary_set_cases=binary_checks,
            limitation='If table and segmentation both miss the same half, this protection cannot recover it; not a whole-table certificate')
        summary=dict(original_geometry_reproduced=len(rows),reasons=dict(Counter(r['reason'] for r in rows)),
            temporal_pairs=pairs,synthetic_preservation=synthetic,contact_GT_used=False,public_scores=None,
            no_new_runtime_candidate=True,uncertainty_bounds_calibrated=False)
        dump(run/'audit.json',dict(summary=summary,geometry=rows,temporal_net=temporal))
        dump(run/'input_identity.json',verified)
        logs.append(json.dumps(summary,ensure_ascii=False));print(json.dumps(summary,ensure_ascii=False))
        print(json.dumps([(r['image_id'],r['simplified_vertices'],round(r['epsilon_to_thickness'],3)) for r in rows]))
        print(json.dumps([(r['frame_id'],r['net']['counts'],r['previous_frame0_line_replay']['counts']) for r in temporal]))
        status.update(status='ok',exit_code=0,finished_at=now(),original_geometry_reproduced=len(rows),synthetic_set_cases=binary_checks)
    except Exception as e:
        status.update(status='failed',exit_code=1,finished_at=now(),error=f'{type(e).__name__}: {e}');logs.append(traceback.format_exc());raise
    finally:
        dump(run/'run_status.json',status);(run/'run.log').write_text('\n'.join(logs)+'\n',encoding='utf8');(run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='utf8')

if __name__=='__main__':main()
