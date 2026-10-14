from pathlib import Path
import json,sys,hashlib,datetime
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path.cwd();O=R/'work/z_miss_20261014/motion_inputs';S=R/'work/z_score_20261014/coverage/frames';sys.path.insert(0,str(R/'work/official_visual_review_20261011/deps'));import cv2
old=json.loads((O/'manual_motion_reference_inputs.json').read_text());d=json.loads(json.dumps(old));d['name']='motion_reference_tables_v2';d['freeze_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();d['protocol_revision']={'from':'v1 fixed midframe only','reason':'中帧遮挡的图像前置检查后，在任何新模型推理和新评分前，由父任务预注册固定fallback顺序。','order':'[n//2, n//4, 3*n//4, 0, n-1]','selection':'第一个四角可可靠读取的帧；不给预测或GT选择机会','v1_retained':True,'no_model_output_or_event_gt_read':True};d['scope']='4 usable image-only reference geometries; 1 occluded unsupported. Motion compensation required for non-reference frames.'
P=np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],[1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],[0,.915],[0,-.915],[-1.37,0],[1.37,0]],float)
f=ImageFont.truetype('/System/Library/Fonts/PingFang.ttc',20)
for a in d['videos']:
 v=a['video_id'];n={'v000019':178,'v000038':197,'v000094':98,'v000106':191,'v000117':178}[v];a['fixed_reference_candidate_order']=[n//2,n//4,3*n//4,0,n-1]
 if a['status']=='supported':a['reference_selection_review']=[{'frame':a['source_frame_id'],'result':'selected','reason':'四台角在同一帧直接可见'}]
 elif v=='v000094':
  a['reference_selection_review']=[{'frame':49,'result':'rejected','reason':'1近右角被近端球员身体遮挡'},{'frame':24,'result':'rejected','reason':'1近右角被球员身体遮挡'},{'frame':73,'result':'rejected','reason':'1近右角被右侧球员身体/手臂遮挡；放大原图检查仍不可见'},{'frame':0,'result':'rejected','reason':'1近右角被球员身体遮挡'},{'frame':97,'result':'rejected','reason':'0近左角被近端球员头部/手臂遮挡'}];a['reason']='全部5个预注册候选帧至少有一个台角遮挡，不拼接角点，不延长线猜角。';a['source_frame_id']=None
 else:
  fr=44;c={'0':[728,537],'1':[693,662],'4':[1193,539],'5':[1223,665]};a.update(status='supported',confidence='medium',reason='固定fallback第2项1/4帧四角可见；本帧参考几何，其他帧必须运动校正。',source_frame_id=fr,source_frame_sha256=hashlib.sha256((O/f'{v}_{fr:04d}.png').read_bytes()).hexdigest(),manual_corners=c,per_corner_source_frame_id={j:fr for j in c},manual_net_top={});a['reference_selection_review']=[{'frame':89,'result':'rejected','reason':'0左上端角被手臂遮挡'},{'frame':44,'result':'selected','reason':'四台角直接可见，球员手臂仅经过端线中段'}]
  H=cv2.getPerspectiveTransform(P[[0,1,4,5]].astype(np.float32),np.array(list(c.values()),np.float32));hh=np.c_[P,np.ones(13)]@H.T;uv=hh[:,:2]/hh[:,2:];uv[[9,10]]=0;vis=np.ones(13,int);vis[[9,10]]=0;pr=['homography_from_four_manual_corners']*13
  for j in [0,1,4,5]:pr[j]='manual_image_point'
  for j in [9,10]:pr[j]='unavailable'
  a.update(table_xy_px=uv.tolist(),visibility=vis.tolist(),point_provenance=pr,H_table_xy_to_image=H.tolist())
  im=Image.open(O/f'{v}_{fr:04d}.png').convert('RGB');dr=ImageDraw.Draw(im);dr.line([tuple(uv[i]) for i in [0,1,5,4,0]],fill='orange',width=3)
  for j,(x,y) in enumerate(uv):
   if not vis[j]:continue
   col='red' if j in [0,1,4,5] else 'cyan';dr.ellipse((x-5,y-5,x+5,y+5),outline=col,width=2);dr.text((x+6,y-25),str(j),font=f,fill=col)
  dr.rectangle((0,0,1920,58),fill='black');dr.text((12,10),'v000117 参考帧44 | 固定次序fallback；其他帧需运动校正；未知网顶mask=0',font=f,fill='white');im.save(O/f'{v}_reference_manual.png');im.crop((600,430,1320,760)).save(O/f'{v}_reference_manual_crop.png')
 a['independent_qc_frame_ids']=[0,n-1]
(O/'reference_tables.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));receipt={'freeze_utc':d['freeze_utc'],'sha256':hashlib.sha256((O/'reference_tables.json').read_bytes()).hexdigest(),'supported':[a['video_id'] for a in d['videos'] if a['status']=='supported'],'unsupported':[a['video_id'] for a in d['videos'] if a['status']!='supported'],'QC_sha256':hashlib.sha256((O/'independent_endpoint_qc.json').read_bytes()).hexdigest()};(O/'v2_freeze_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2));print(receipt)
