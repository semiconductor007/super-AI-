"""Official uplifting network with a minimal constants-only import bridge.

No detector or training module is imported. The network forward is unmodified.
"""
import ast
import importlib.util
import sys
import types
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE/'deps'))
import torch

def constants_from_source():
    scope={'np':np}
    wanted={'HEIGHT','WIDTH','MAX_FPS','TABLE_HEIGHT','TABLE_LENGTH','TABLE_WIDTH','table_points',
            'KEYPOINT_VISIBLE','KEYPOINT_INVISIBLE'}
    files=[BASE/'upstream/tabledetection/helper_tabledetection.py',BASE/'upstream/uplifting/helper.py']
    for path in files:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node,ast.Assign):
                names={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
                if names and names<=wanted:
                    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return {k:scope[k] for k in wanted}

CONSTANTS=constants_from_source()
TABLE=np.asarray(CONSTANTS['table_points'])

def load_backend():
    helper=types.ModuleType('uplifting.helper')
    for k,v in CONSTANTS.items():setattr(helper,k,v)
    sys.modules['uplifting.helper']=helper
    path=BASE/'upstream/uplifting/model.py'
    spec=importlib.util.spec_from_file_location('frozen_uplifting_model',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    checkpoint=torch.load(BASE/'weights/official_uplifting_ours.pt',map_location='cpu',weights_only=True)
    info=checkpoint['additional_info']
    model=module.get_model(name=info['name'],size=info['size'],mode=info['tabletoken_mode'],time_rotation=info['time_rotation'])
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.eval()
    return model,info

def old_to_world(p):
    p=np.asarray(p)
    return np.stack([p[...,1]-1.37,.7625-p[...,0],p[...,2]+.76],axis=-1)

def world_to_old(p):
    p=np.asarray(p)
    return np.stack([.7625-p[...,1],p[...,0]+1.37,p[...,2]-.76],axis=-1)

def project_old(p,camera):
    K=np.asarray(camera['K']);R=np.asarray(camera['R_world_to_camera']);t=np.asarray(camera['t_world_to_camera_m'])
    q=np.asarray(p)@R.T+t;hp=q@K.T
    assert np.all(q[...,2]>0)
    return hp[...,:2]/hp[...,2:3]

def table_uv(camera):return project_old(world_to_old(TABLE),camera)

def pack(xy,times,table,resolution=(1920,1080),padding=50,visibility=None):
    xy=np.asarray(xy,float);times=np.asarray(times,float);table=np.asarray(table,float)
    n=len(xy);length=max(padding,n+1) # at least one masked token: official mask implementation needs both values.
    assert np.isfinite(xy).all() and np.isfinite(table).all() and np.isfinite(times).all()
    assert np.all(np.diff(times)>0)
    ball=np.zeros((1,length,2),np.float32);ts=np.zeros((1,length),np.float32);mask=np.zeros((1,length),np.float32)
    ball[0,:n]=xy/np.array(resolution);ts[0,:n]=times-times[0];mask[0,:n]=1
    tb=np.ones((1,13,3),np.float32);tb[0,:,:2]=table/np.array(resolution)
    if visibility is not None:tb[0,:,2]=visibility
    return tuple(torch.from_numpy(a) for a in [ball,tb,mask,ts])

def predict(model,xy,times,table,resolution=(1920,1080),padding=50,visibility=None):
    inputs=pack(xy,times,table,resolution,padding,visibility)
    with torch.inference_mode():spin,pos=model(*inputs)
    pos=pos[0,:len(xy)].numpy()
    assert np.isfinite(pos).all()
    return pos,spin[0].numpy()

def diagnostics(pos,xy,camera):
    old=world_to_old(pos);image=project_old(old,camera);residual=np.linalg.norm(image-xy,axis=1)
    z=old[:,2]-.02
    valleys=[]
    for i in range(2,len(z)-2):
        if z[i]-z[i-2]<0<z[i+2]-z[i] and z[i]<=z[i-1] and z[i]<z[i+1]:
            valleys.append(dict(index=i,bottom_height_m=float(z[i]),delta_before_m=float(z[i]-z[i-2]),
                                delta_after_m=float(z[i+2]-z[i]),
                                in_table_xy=bool(0<=old[i,0]<=1.525 and 0<=old[i,1]<=2.74)))
    return dict(ball_world_m=pos.tolist(),ball_old_world_m=old.tolist(),z_bottom_m=z.tolist(),
                projected_xy=image.tolist(),reprojection_residual_px=residual.tolist(),
                reprojection_rms_px=float(np.sqrt(np.mean(residual**2))),
                reprojection_max_px=float(residual.max()),valleys=valleys)
