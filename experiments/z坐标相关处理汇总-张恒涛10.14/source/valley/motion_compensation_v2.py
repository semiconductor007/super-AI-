"""Image-only camera-motion compensation, with held-out 2-D registration QC.

Fits a global similarity transform (pan/zoom/in-plane rotation), NOT a mapping
from image y to physical z. No event labels or ball trajectory inform fitting.
"""
from pathlib import Path
import sys,json,hashlib,time
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parents[1];R=B.parents[1]
sys.path.insert(0,str(R/'work/official_visual_review_20261011/deps'))
import cv2,numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def read(p):return json.loads(Path(p).read_text())
def apply(p,H):
 p=np.asarray(p,float);return p@np.asarray(H)[:2,:2].T+np.asarray(H)[:2,2]

def freeze():
 cfg={'version':'camera-compensation-fixed-v2','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
 'videos':['v000019','v000038','v000094','v000106','v000117'],
 'purpose':'extend previous 5 unsupported moving-camera scenes; no physical-z accuracy claim',
 'reference_frame':'first image-readable four-corner frame in fixed order [n//2,n//4,3*n//4,0,n-1]; manual input from that reference; v1 middle-only amendment after image occlusion review before new inference/scoring',
 'transform':'source native image -> reference native image, 4DOF similarity via RANSAC; directly match each frame to reference, no sequential drift',
 'image_features':'SIFT at half resolution, maximum2500 features, contrast .02, edge10, sigma1.6; mutual-best Lowe ratio.75',
 'feature_roi':'reference table corner bounding box expanded250px horizontally,180vertically, clipped image, excluding top100px and bottom100px; same ROI in all frames; no player/ball labels',
 'training_split':'sorted feature matches; every fourth held out, other3/4 used to fit; heldout never refit',
 'ransac_px':3.,'ransac_confidence':.995,'ransac_max_iters':3000,
 'quality':{'min_matches':32,'min_train_inliers':20,'min_inlier_ratio':.5,'min_holdout':8,
   'holdout_median_max_px':2.5,'holdout_p75_max_px':5.,'inlier_span_min_x_px':160.,'inlier_span_min_y_px':80.,
   'scale_range':[.7,1.4],'rotation_abs_max_degrees':10.,'table_centroid_displacement_max_px':384.},
 'quality_note':'registration QC only, not confidence interval or proof of no parallax/accurate physical height',
 'reference_identity':'exact reference frame uses identity; other frames require QC',
 'failed_registration':'unknown; omit corresponding trajectory observations, do not interpolate; apply same >=5points/two each side model support',
 'model_inputs':'stabilize official original observed ball points with image-only transforms, retain real timestamps and fixed reference table points',
 'model_outputs':'same frozen zvalley/5cm/XY gates; report original unmodified ball xy at event frame',
 'manual_qc':'independent first/last visible table corners checked after transforms; no fit/tuning from these checks',
 'no_event_gt_read':True,'no_ball_track_read_for_registration':True,'seed':20261014,
 'code_sha256':sha(__file__)}
 dump(B/'protocols/motion_protocol_v2.json',cfg);print('motion protocol frozen',sha(B/'protocols/motion_protocol_v2.json'))

def fit_frame(kp,des,refkp,refdes,centroid,cfg,matcher):
 q=cfg['quality'];d={'status':'unknown'}
 if des is None or refdes is None or len(des)<2 or len(refdes)<2:return {**d,'reason':'insufficient_features'}
 pairs=matcher.knnMatch(des,refdes,k=2);back=matcher.match(refdes,des)
 reverse={m.queryIdx:m.trainIdx for m in back}
 good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
 good.sort(key=lambda m:(m.queryIdx,m.trainIdx));d['matches']=len(good)
 if len(good)<q['min_matches']:return {**d,'reason':'insufficient_matches'}
 src=np.array([kp[m.queryIdx].pt for m in good])*2;dst=np.array([refkp[m.trainIdx].pt for m in good])*2
 test=np.arange(len(good))%4==0;train=~test
 M,mask=cv2.estimateAffinePartial2D(src[train],dst[train],method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=3000,confidence=.995,refineIters=10)
 if M is None:return {**d,'reason':'fit_failed'}
 H=np.vstack([M,[0,0,1]]);inliers=mask.ravel().astype(bool);res=np.linalg.norm(apply(src[test],H)-dst[test],axis=1)
 span=np.ptp(src[train][inliers],axis=0) if inliers.any() else np.zeros(2)
 scale=float(np.hypot(M[0,0],M[1,0]));angle=float(np.degrees(np.arctan2(M[1,0],M[0,0])))
 disp=float(np.linalg.norm(apply(np.array([centroid]),H)[0]-centroid))
 stats={'train_count':int(train.sum()),'train_inliers':int(inliers.sum()),'train_inlier_ratio':float(inliers.mean()),
 'holdout_count':int(test.sum()),'holdout_median_px':float(np.median(res)),'holdout_p75_px':float(np.percentile(res,75)),
 'inlier_span_px':span.tolist(),'scale':scale,'rotation_degrees':angle,'table_centroid_displacement_px':disp}
 gates={'train_inliers':stats['train_inliers']>=q['min_train_inliers'],'inlier_ratio':stats['train_inlier_ratio']>=q['min_inlier_ratio'],
 'holdout_count':stats['holdout_count']>=q['min_holdout'],'median':stats['holdout_median_px']<=q['holdout_median_max_px'],
 'p75':stats['holdout_p75_px']<=q['holdout_p75_max_px'],'span_x':span[0]>=q['inlier_span_min_x_px'],'span_y':span[1]>=q['inlier_span_min_y_px'],
 'scale':q['scale_range'][0]<=scale<=q['scale_range'][1],'rotation':abs(angle)<=q['rotation_abs_max_degrees'],
 'displacement':disp<=q['table_centroid_displacement_max_px']}
 return {**d,'status':'accepted' if all(gates.values()) else 'unknown','reason':'registration_pass' if all(gates.values()) else 'registration_qc_failed',
  'H_source_to_reference':H.tolist(),'stats':stats,'gates':gates,
  'validation_matches':{'source_xy':src[test].tolist(),'reference_xy':dst[test].tolist(),'residual_px':res.tolist()}}

def run():
 cfg=read(B/'protocols/motion_protocol_v2.json');assert sha(__file__)==cfg['code_sha256']
 inp=B/'motion_inputs/reference_tables.json';data=read(inp)
 dump(B/'protocols/motion_input_seal.json',{'table_inputs_sha256':sha(inp),'path':str(inp),'protocol_sha256':sha(B/'protocols/motion_protocol_v2.json')})
 refs={x['video_id']:x for x in data['videos']};assert set(refs)==set(cfg['videos'])
 oldcfg=read(R/'work/z_score_20261014/protocols/public_pilot.json')
 cv2.setNumThreads(1);cv2.setRNGSeed(cfg['seed']);sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02,edgeThreshold=10,sigma=1.6);matcher=cv2.BFMatcher(cv2.NORM_L2)
 start=time.perf_counter();allresults=[]
 for vid in cfg['videos']:
  ref=refs[vid];meta=oldcfg['sources'][vid]['meta'];video=oldcfg['sources'][vid]['inputs']['video']
  assert sha(video['path'])==video['sha256']==ref['source_video_sha256']
  assert ref['source_frame_id'] in [meta['n_frames']//2,meta['n_frames']//4,3*meta['n_frames']//4,0,meta['n_frames']-1] if ref['status']=='supported' else True
  if ref['status']!='supported':
   result={'video_id':vid,'status':'unsupported_reference_geometry','frames':[],'table_input':ref};dump(B/'runs/motion'/f'{vid}.json',result);continue
  cap=cv2.VideoCapture(video['path']);frames=[];pts=[]
  while True:
   ok,f=cap.read()
   if not ok:break
   frames.append(cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(960,540)));pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000.)
  cap.release();assert len(frames)==meta['n_frames'];assert np.all(np.diff(pts)>0)
  corners=np.array(ref['table_xy_px'])[[0,1,4,5]];centroid=corners.mean(0)
  lo=np.maximum(corners.min(0)-[250,180],[0,100]);hi=np.minimum(corners.max(0)+[250,180],[1920,980])
  mask=np.zeros((540,960),np.uint8);a=np.floor(lo/2).astype(int);b=np.ceil(hi/2).astype(int);mask[a[1]:b[1],a[0]:b[0]]=255
  refkp,refdes=sift.detectAndCompute(frames[ref['source_frame_id']],mask);out=[]
  for f,im in enumerate(frames):
   cv2.setRNGSeed(cfg['seed']+f)
   if f==ref['source_frame_id']:
    d={'status':'accepted','reason':'reference_identity','H_source_to_reference':np.eye(3).tolist()}
   else:
    kp,des=sift.detectAndCompute(im,mask);d=fit_frame(kp,des,refkp,refdes,centroid,cfg,matcher)
   out.append({'frame_id':f,**d})
  result={'video_id':vid,'status':'complete','table_input':ref,'source_video_sha256':video['sha256'],
     'protocol_sha256':sha(B/'protocols/motion_protocol_v2.json'),'input_seal_sha256':sha(B/'protocols/motion_input_seal.json'),
     'feature_roi_native':[lo.tolist(),hi.tolist()],'reference_keypoints':len(refkp),'source_pts_s':pts,'frames':out,
     'accepted_frames':sum(x['status']=='accepted' for x in out),'total_frames':len(out)}
  dest=B/'runs/motion'/f'{vid}.json';dump(dest,result)
  allresults.append({'video_id':vid,'path':str(dest),'sha256':sha(dest),'accepted_frames':result['accepted_frames'],'total_frames':len(out)})
  print(json.dumps(allresults[-1],ensure_ascii=False),flush=True)
 dump(B/'runs/motion_receipt.json',{'status':'complete','results':allresults,'elapsed_s':time.perf_counter()-start,
  'protocol_sha256':sha(B/'protocols/motion_protocol_v2.json'),'input_seal_sha256':sha(B/'protocols/motion_input_seal.json'),
  'GT_and_ball_tracks_used_for_registration':False})

if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:run()
