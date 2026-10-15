"""Fixed automatic-input z feasibility. Analysis tool, no deployable Solution."""
import argparse,ast,hashlib,importlib.util,json,sys,time,traceback,types,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
E=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item() if hasattr(v,'item') else str(v));f.write('\n')
def mod(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--dependencies',type=Path,required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--resume-from',type=Path);a=ap.parse_args()
 W=a.workspace;T=W/'experiments/z坐标相关处理汇总-张恒涛10.14';run=E/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(__file__,run/'source_snapshot.py');shutil.copyfile(Path(__file__).with_name('backend_compat.py'),run/'backend_compat_snapshot.py')
 state=dict(status='running',started_at=now(),exit_code=None,videos_completed=0,z_forwards=0,training_runs=0,full_inference_FPS=None,event_GT_read=False);dump(run/'started.json',state)
 def status():
  (run/'run_status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
 try:
  sys.path.insert(0,str(a.dependencies));import cv2,numpy as np,torch
  assert torch.__version__=='2.1.2+cpu' and np.__version__=='1.26.4';torch.set_num_threads(4);torch.manual_seed(20261014);cv2.setNumThreads(1)
  cfg=read(E/'protocol.json');table_path=W/'experiments/20261014_z_table_keypoints/runs/public_reference_combined_v001/all_results.json';assert sha(table_path)==cfg['table_source_sha256']
  resume=read(E/'analysis/cached_v002_resume_receipt.json') if a.resume_from else None
  if resume:
   assert sha(E/'protocol.json')==resume['protocol_sha256'] and sha(a.resume_from/'source_snapshot.py')==resume['source_sha256']
   for name,digest in resume['records'].items():assert sha(a.resume_from/'videos'/name)==digest
   state['reused_z_forwards']=resume['z_forwards_in_previous_run']
  table={r['video_id']:r for r in read(table_path)['selected']};weight=E/'weights/uplifting_ours.pt';assert sha(weight)==cfg['z_checkpoint_sha256']
  for x in read(W/'experiments/20261014_z_handoff_intake/analysis/checkout_receipt.json')['entries']:assert sha(W/x['path'])==x['sha256']
  rawroot=W/'experiments/20261014_combo_conflict_selection/runs/full_v001'
  for rel,digest in read(rawroot/'received_identity.json').items():assert sha(rawroot/rel)==digest
  own=W/'experiments/20261014_z_combo_audit/runs/saved_v001/ours/predictions.jsonl'
  old_own_score=read(W/'experiments/20261014_z_combo_audit/analysis/saved_diagnostic.json')['scores']['ours']
  # Constants-only bridge identical to the reviewed teammate adapter.
  source=T/'source/backend/upstream_source_excerpt';scope={'np':np};wanted={'HEIGHT','WIDTH','MAX_FPS','TABLE_HEIGHT','TABLE_LENGTH','TABLE_WIDTH','table_points','KEYPOINT_VISIBLE','KEYPOINT_INVISIBLE'}
  for p in [source/'tabledetection/helper_tabledetection.py',source/'uplifting/helper.py']:
   for n in ast.parse(p.read_text(encoding='utf-8')).body:
    if isinstance(n,ast.Assign):
     names={x.id for t in n.targets for x in ast.walk(t) if isinstance(x,ast.Name)}
     if names and names<=wanted:exec(compile(ast.Module(body=[n],type_ignores=[]),str(p),'exec'),scope)
  helper=types.ModuleType('uplifting.helper')
  for key in wanted:setattr(helper,key,scope[key])
  sys.modules['uplifting.helper']=helper;U=mod('frozen_auto_uplifting',source/'uplifting/model.py');checkpoint=torch.load(weight,map_location='cpu',weights_only=True);info=checkpoint['additional_info'];model=U.get_model(name=info['name'],size=info['size'],mode=info['tabletoken_mode'],time_rotation=info['time_rotation']);model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
  from backend_compat import install
  native=torch.nn.functional.scaled_dot_product_attention;safe=install(U,torch)
  assert torch.nn.functional.scaled_dot_product_attention is native
  test_q=torch.zeros(1,1,3,2);test_mask=torch.tensor([[[[0.,0.,float('-inf')],[0.,0.,float('-inf')],[float('-inf'),float('-inf'),float('-inf')]]]])
  original=native(test_q,test_q,test_q,attn_mask=test_mask,dropout_p=0.);fixed=safe(test_q,test_q,test_q,attn_mask=test_mask,dropout_p=0.)
  assert torch.isfinite(fixed).all() and torch.equal(original[:,:,:2],fixed[:,:,:2]) and torch.equal(fixed[:,:,2],torch.zeros_like(fixed[:,:,2]))
  assert all(torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values())
  first=next(iter(table.values()));v=first['video_id'];d=read(rawroot/'Release_v001/diagnostics'/f'{v}_events.json');points=[r for r in d['raw_detections'] if not r['center_is_padding'] and r['detection'] is not None and r['detection']['conf']>=.75][:5];preds=[]
  for length in [6,50,60]:
   ball=np.zeros((1,length,2),np.float32);times=np.zeros((1,length),np.float32);valid=np.zeros((1,length),np.float32);tb=np.ones((1,13,3),np.float32);ball[0,:5]=np.array([[r['detection']['x'],r['detection']['y']] for r in points])/[1920,1080];times[0,:5]=np.array([r['observed_frame_id']-points[0]['observed_frame_id'] for r in points])/25;valid[0,:5]=1;tb[0,:,:2]=np.array(first['table_xy_px'])/[1920,1080];tb[0,:,2]=first['visibility']
   with torch.inference_mode():spin,position=model(*(torch.from_numpy(x) for x in [ball,tb,valid,times]))
   assert torch.isfinite(position).all();preds.append(position[0,:5].numpy())
  padding_difference=max(float(np.max(abs(p-preds[0]))) for p in preds[1:]);assert padding_difference<1e-4
  dump(run/'compatibility.json',dict(ordinary_rows_unchanged=True,empty_rows_zero=True,padding_lengths=[6,50,60],max_valid_position_difference=padding_difference,synthetic_model_forwards=3,torch_global_unmodified=True,weights_unchanged=True))
  M=mod('frozen_motion_fit',T/'source/valley/motion_compensation_v2.py');mcfg=read(T/'records/motion_protocol_v2.json')
  manifest=read(T/'reproduce/height/manifest.json')['videos'];vidpaths={x['video_id']:x for x in read(W/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')};source_receipts=[];zby={}
  for meta in manifest:
   vid=meta['video_id'];dpath=rawroot/'Release_v001/diagnostics'/f'{vid}_events.json';d=read(dpath);n=meta['n_frames'];tr=[None]*n
   if resume and vid+'.json' in resume['records']:
    path=a.resume_from/'videos'/f'{vid}.json';r=read(path);zby[vid]=r['events'];source_receipts.append(dict(video_id=vid,path=str(path),sha256=sha(path),table_supported=r['table_supported'],accepted_registration_frames=r.get('accepted_registration_frames'),z_events=len(r['events']),inferred_windows=sum(x['status']=='inferred' for x in r['windows']),reused=True));state['videos_completed']+=1;status();continue
   for r in d['raw_detections']:
    f=r['observed_frame_id']
    if not r['center_is_padding'] and 0<=f<n:tr[f]=r['detection']
   result=dict(video_id=vid,table_source='automatic_b2_first_fixed_qc',table_supported=vid in table,candidates=[],events=[],windows=[],registration=[])
   if vid in table:
    ref=table[vid];video=Path(vidpaths[vid]['path']);assert sha(video)==vidpaths[vid]['actual_sha256'];cap=cv2.VideoCapture(str(video));frames=[];ts=[]
    while True:
     ok,bgr=cap.read()
     if not ok:break
     assert bgr.shape[:2]==(1080,1920);frames.append(cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(960,540)));ts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000.)
    cap.release();assert len(frames)==n;ts=np.array(ts);assert np.isfinite(ts).all() and np.all(np.diff(ts)>0)
    result['timestamp_max_deviation_from_nominal_sec']=float(np.max(abs(ts-np.arange(n)/meta['fps'])))
    tb=np.array(ref['table_xy_px']);corners=tb[[0,1,4,5]];centroid=corners.mean(0);lo=np.maximum(corners.min(0)-[250,180],[0,100]);hi=np.minimum(corners.max(0)+[250,180],[1920,980]);mask=np.zeros((540,960),np.uint8);aa=np.floor(lo/2).astype(int);bb=np.ceil(hi/2).astype(int);mask[aa[1]:bb[1],aa[0]:bb[0]]=255
    sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02,edgeThreshold=10,sigma=1.6);matcher=cv2.BFMatcher(cv2.NORM_L2);ridx=ref['frame_id'];refkp,refdes=sift.detectAndCompute(frames[ridx],mask);good={}
    for f,im in enumerate(frames):
     cv2.setRNGSeed(mcfg['seed']+f)
     if f==ridx:r=dict(status='accepted',reason='reference_identity',H_source_to_reference=np.eye(3).tolist())
     else:
      kp,des=sift.detectAndCompute(im,mask);r=M.fit_frame(kp,des,refkp,refdes,centroid,mcfg,matcher)
     result['registration'].append(dict(frame_id=f,**r))
     if r['status']=='accepted':good[f]=np.array(r['H_source_to_reference'])
    fs=[f for f,q in enumerate(tr) if q is not None and q['conf']>=.75 and f in good];warped={f:(good[f]@np.array([tr[f]['x'],tr[f]['y'],1.]))[:2] for f in fs}
    result.update(reference_frame=ridx,accepted_registration_frames=len(good),frames=n,table_xy_px=tb.tolist(),table_visibility=ref['visibility'])
    for f,q in enumerate(tr):
     if q is None or q['conf']<.75:continue
     ff=[g for g in fs if abs(ts[g]-ts[f])<=.16+1e-9];window=dict(center=f,frames=ff)
     if f not in good:window['status']='unknown_registration'
     elif len(ff)<5 or ff.index(f)<2 or len(ff)-ff.index(f)-1<2:window['status']='unknown_observation_support'
     else:
      xy=np.array([warped[g] for g in ff]);length=max(50,len(ff)+1);ball=np.zeros((1,length,2),np.float32);times=np.zeros((1,length),np.float32);valid=np.zeros((1,length),np.float32);table_input=np.ones((1,13,3),np.float32)
      ball[0,:len(ff)]=xy/[1920,1080];times[0,:len(ff)]=ts[ff]-ts[ff][0];valid[0,:len(ff)]=1;table_input[0,:,:2]=tb/[1920,1080];table_input[0,:,2]=ref['visibility']
      with torch.inference_mode():spin,pos=model(*(torch.from_numpy(x) for x in [ball,table_input,valid,times]))
      state['z_forwards']+=1;xyz=pos[0,:len(ff)].numpy();assert np.isfinite(xyz).all();old=np.stack([.7625-xyz[:,1],xyz[:,0]+1.37,xyz[:,2]-.76],axis=-1);z=old[:,2]-.02;k=ff.index(f);valley=bool(z[k]-z[k-2]<0<z[k+2]-z[k] and z[k]<=z[k-1] and z[k]<z[k+1]);window.update(status='inferred',z_bottom_m=z.tolist(),old_world_m=old.tolist(),center_is_valley=valley)
      if valley:result['candidates'].append(dict(frame_id=f,x=q['x'],y=q['y'],z_bottom_m=float(z[k]),old_xyz_m=old[k].tolist(),height_pass=bool(abs(z[k])<=.05),xy_pass=bool(0<=old[k,0]<=1.525 and 0<=old[k,1]<=2.74)))
     result['windows'].append(window)
    for c in result['candidates']:
     if c['height_pass'] and c['xy_pass'] and (not result['events'] or c['frame_id']-result['events'][-1]['frame_id']>=10):result['events'].append({k:c[k] for k in ['frame_id','x','y']})
   zby[vid]=result['events'];path=run/'videos'/f'{vid}.json';dump(path,result);source_receipts.append(dict(video_id=vid,path=str(path),sha256=sha(path),table_supported=vid in table,accepted_registration_frames=result.get('accepted_registration_frames'),z_events=len(result['events']),inferred_windows=sum(x['status']=='inferred' for x in result['windows'])))
   state['videos_completed']+=1;status();print(json.dumps(source_receipts[-1]),flush=True)
  S=mod('fixed_public_scorer',T/'reproduce/height/frozen_scorer.py');byid={m['video_id']:m for m in manifest};ownby=S.load_events(own,byid);arms={'current_2d':ownby,'auto_z':zby,'auto_z_then_2d_gap10':{}}
  for vid in byid:
   out=[dict(p) for p in zby[vid]]
   for p in sorted(ownby[vid],key=lambda x:x['frame_id']):
    if all(abs(p['frame_id']-q['frame_id'])>=10 for q in out):out.append({k:p[k] for k in ['frame_id','x','y']})
   arms['auto_z_then_2d_gap10'][vid]=sorted(out,key=lambda x:x['frame_id'])
  for arm,values in arms.items():
   path=run/arm/'predictions.jsonl';path.parent.mkdir(parents=True)
   with path.open('x',encoding='utf-8') as f:
    for vid in byid:
     for p in values[vid]:f.write(json.dumps(dict(video_id=vid,**{k:p[k] for k in ['frame_id','x','y']}))+'\n')
  # All three outputs are already sealed before GT is loaded.
  gt=S.load_events(T/'reproduce/height/gt_public.jsonl',byid,ground_truth=True);state['event_GT_read']=True;scores={}
  for arm in arms:
   pred=S.load_events(run/arm/'predictions.jsonl',byid);rows=[dict(video_id=m['video_id'],angle=m['angle'],**S.score_events(pred[m['video_id']],gt[m['video_id']])) for m in manifest];angles=[]
   for angle in S.ANGLES:
    c={k:sum(x[k] for x in rows if x['angle']==angle) for k in ['tp','fp','fn']};p=S.prf(**c);angles.append(dict(angle=angle,**p,accuracy_points=25*p['f1']))
   c={k:sum(x[k] for x in rows) for k in ['tp','fp','fn']};scores[arm]=dict(**S.prf(**c),accuracy_out_of_75=sum(x['accuracy_points'] for x in angles),per_angle=angles,per_video=rows)
  assert abs(scores['current_2d']['accuracy_out_of_75']-old_own_score['accuracy_out_of_75'])<1e-12
  result=dict(finished_at=now(),protocol_sha256=sha(E/'protocol.json'),code_sha256=sha(Path(__file__)),table_input_sha256=sha(table_path),z_weight_sha256=sha(weight),model_info=info,scores=scores,videos=source_receipts,training_runs=0,z_forwards=state['z_forwards'],full_inference_FPS=None,table_image_forwards_in_prior_stage=75,manual_table_inputs_used=False,training154_read=False,server_access=False,limits=['Known public-development data','Saved detector stream, no complete inference FPS','Automatic geometric consistency is not calibrated physical truth'])
  dump(run/'result.json',result);dump(E/'analysis/cached_auto_result.json',result);state.update(status='ok',finished_at=now(),exit_code=0);print(json.dumps({k:{kk:s[kk] for kk in ['tp','fp','fn','accuracy_out_of_75']} for k,s in scores.items()}),flush=True)
 except BaseException as ex:state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(ex).__name__}: {ex}');traceback.print_exc();raise
 finally:status();(run/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
