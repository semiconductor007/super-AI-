"""Frozen exploratory experiment; no event label file is loaded."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from backend import BASE,ROOT,CONSTANTS,TABLE,torch,load_backend,predict,table_uv,old_to_world,world_to_old,project_old,diagnostics,pack

sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
camera_path=ROOT/'work/z_reconstruction_20261013/camera/camera.json'
variations_path=ROOT/'work/z_reconstruction_20261013/camera/camera_variations.json'
track_path=ROOT/'work/local_improvement_20261013/runs/e01/v000037/official_reference_track.jsonl'
pts_path=ROOT/'work/z_relative_20261013/runs/relative_v000037.json'
segments_path=BASE/'inputs_review/frozen_segments.json'
camera=json.loads(camera_path.read_text())['nominal']
variations=json.loads(variations_path.read_text())
segments=json.loads(segments_path.read_text())
track=[json.loads(l) for l in track_path.read_text().splitlines()]
pts=np.array(json.loads(pts_path.read_text())['source_pts'])
cfg={'purpose':'pretrained 2D-to-3D feasibility on official tracks, no claimed real z ground truth',
     'source_commit':'1a64bf6488f3a142f733e73e8de00bfecf044b23','model_arm':'ours only; no checkpoint selection',
     'device':'cpu','threads':4,'confidence':.75,'padding':50,'resolution':[1920,1080],
     'table_input':'13 points projected from pre-existing manually assisted camera; provided, not independently observed',
     'table_top_ground_z_m':.76,'radius_m':.02,'z_display':'raw predicted ball-bottom clearance, never shifted to make contact',
     'segments_file':str(segments_path.relative_to(ROOT)),
     'geometry_quality_gate_rms_px':3.,'diagnostic_contact_band_m':.05,
     'valley_rule':'local minimum with two observed points on each side and negative/positive finite height changes',
     'main_ball_noise_trials':16,'ball_noise_sigma_px':1.5,'seed':20261014,
     'camera_variation_indices':np.linspace(0,len(variations)-1,16,dtype=int).tolist(),
     'synthetic_times_s':(np.arange(-8,9)*.04).tolist(),
     'synthetic_types':['table_bounce','high_air_impulse','smooth_flight','below_table_bounce'],
     'synthetic_cameras':['nominal_long_lens','moderate_camera'],
     'synthetic_noise_px':[0,1.5],
     'synthetic_note':'diagnostic controls with simple gravity, not complete training physics or a model performance benchmark',
     'no_fitting_or_parameter_tuning':True,'no_event_labels_loaded':True,
     'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [camera_path,variations_path,track_path,pts_path,segments_path,
       BASE/'weights/official_uplifting_ours.pt',BASE/'upstream/uplifting/model.py',BASE/'upstream/uplifting/helper.py',
       BASE/'code/backend.py',Path(__file__)]}}
with (BASE/'protocols/backend_protocol.json').open('x') as f:json.dump(cfg,f,indent=2)
torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed'])
start=time.perf_counter();model,metadata=load_backend()
result={'protocol_sha256':sha(BASE/'protocols/backend_protocol.json'),'model_metadata':metadata,
        'torch_version':torch.__version__,'device':'cpu','real':[],'synthetic':[],'sensitivity':[]}

for seg in segments['segments']:
    fs=seg['observations_used'];xy=np.array([[track[f]['x'],track[f]['y']] for f in fs]);ts=pts[fs]
    assert all(track[f]['visible'] and track[f]['confidence']>=.75 for f in fs)
    pos,spin=predict(model,xy,ts,table_uv(camera))
    d=diagnostics(pos,xy,camera)
    for v in d['valleys']:v['frame']=fs[v['index']]
    r={'id':seg['id'],'role':seg['role'],'frames':fs,'source_pts_s':ts.tolist(),'input_xy':xy.tolist(),
       'spin_world_unvalidated':spin.tolist(),**d}
    result['real'].append(r)
    print(json.dumps({'real':r['id'],'rms_px':r['reprojection_rms_px'],'z':r['z_bottom_m'],'valleys':r['valleys']}),flush=True)

main=result['real'][0];fs=main['frames'];xy=np.array(main['input_xy']);ts=pts[fs]
reference=np.array(main['ball_world_m'])
checks=[]
# Meaningful adapter invariants: scale, padding, and independent coordinate geometry.
p,_=predict(model,xy*2,ts,table_uv(camera)*2,resolution=(3840,2160))
checks.append({'check':'resolution_scale_invariance','max_m':float(np.max(np.abs(reference-p))),'pass':bool(np.allclose(reference,p,atol=1e-6))})
p,_=predict(model,xy,ts,table_uv(camera),padding=64)
checks.append({'check':'padding_invariance','max_m':float(np.max(np.abs(reference-p))),'pass':bool(np.allclose(reference,p,atol=2e-5))})
contract=json.loads((BASE/'audit/source_contract_check.json').read_text())
checks.append({'check':'table_order_matches_independent_source_audit','pass':bool(np.allclose(TABLE,contract['upstream_table13_world_m'],atol=1e-12))})
q=np.array([[.3,1.2,.2],[1.1,2.1,-.1]])
checks.append({'check':'world_frame_roundtrip','pass':bool(np.allclose(q,world_to_old(old_to_world(q)),atol=1e-12))})
result['adapter_checks']=checks
assert all(c['pass'] for c in checks),checks

rng=np.random.default_rng(cfg['seed'])
for trial in range(cfg['main_ball_noise_trials']):
    nxy=xy+rng.normal(0,cfg['ball_noise_sigma_px'],xy.shape)
    p,_=predict(model,nxy,ts,table_uv(camera));d=diagnostics(p,nxy,camera)
    for v in d['valleys']:v['frame']=fs[v['index']]
    result['sensitivity'].append({'kind':'ball_noise','trial':trial,**d})
for idx in cfg['camera_variation_indices']:
    c=variations[idx];p,_=predict(model,xy,ts,table_uv(c));d=diagnostics(p,xy,c)
    for v in d['valleys']:v['frame']=fs[v['index']]
    result['sensitivity'].append({'kind':'camera_variation','index':idx,**d})

def moderate_camera():
    C=np.array([1.2,-8.,6.]);target=np.array([.7625,1.37,.2])
    z=target-C;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);y=np.cross(z,x)
    R=np.stack([x,y,z]);K=np.array([[2000,0,960],[0,2000,540],[0,0,1.]])
    return {'K':K.tolist(),'R_world_to_camera':R.tolist(),'t_world_to_camera_m':(-R@C).tolist()}

t=np.array(cfg['synthetic_times_s'])
for camera_name,c in [('nominal_long_lens',camera),('moderate_camera',moderate_camera())]:
    for kind in cfg['synthetic_types']:
        if kind=='smooth_flight':z=1.2-.2*t-4.905*t*t
        else:
            base={'table_bounce':.02,'high_air_impulse':.52,'below_table_bounce':-.28}[kind]
            z=base+np.where(t<0,-2.2*t,1.87*t)-4.905*t*t
        true_old=np.c_[.7625+1.1*t,1.37+3*t,z]
        ideal=project_old(true_old,c)
        for noise in cfg['synthetic_noise_px']:
            uv=ideal+rng.normal(0,noise,ideal.shape)
            p,_=predict(model,uv,t,table_uv(c));d=diagnostics(p,uv,c);pred_old=world_to_old(p)
            d['z_rmse_m']=float(np.sqrt(np.mean((pred_old[:,2]-z)**2)))
            d['position_rmse_m']=float(np.sqrt(np.mean(np.sum((pred_old-true_old)**2,axis=1))))
            r={'kind':kind,'camera':camera_name,'noise_px':noise,'true_old_world_m':true_old.tolist(),
               'expected_contact':kind=='table_bounce',**d}
            result['synthetic'].append(r)
result['elapsed_seconds']=time.perf_counter()-start
with (BASE/'runs/backend_results.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
summary={'real':[{'id':r['id'],'rms_px':r['reprojection_rms_px'],'valley_frames':[v['frame'] for v in r['valleys']]} for r in result['real']],
         'main_sensitivity_valleys':[{k:r[k] for k in ['kind','valleys']} for r in result['sensitivity']],
         'synthetic':[{'kind':r['kind'],'camera':r['camera'],'noise':r['noise_px'],'z_rmse_m':r['z_rmse_m'],'valleys':r['valleys']} for r in result['synthetic']],
         'adapter_checks':checks,'elapsed_seconds':result['elapsed_seconds']}
with (BASE/'runs/backend_summary.json').open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps({'complete':True,'elapsed_s':result['elapsed_seconds'],'adapter_checks':checks}),flush=True)
