"""Relative height investigation; no table-height constraint, no event labels.

Same gravity and camera as the earlier experiment. Shared-horizontal mode adds
one explicit physical approximation, not an observed fact about every impact.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'z_reconstruction_20261013/code'))
from core import design, huber


def parameter_map(mode):
    if mode=='free': return np.eye(9)
    if mode=='shared_horizontal':
        S=np.zeros((9,7));S[:3,:3]=np.eye(3)
        S[3,3]=S[6,3]=S[4,4]=S[7,4]=S[5,5]=S[8,6]=1
        return S
    if mode=='null':
        S=np.zeros((9,6));S[:3,:3]=np.eye(3);S[3:6,3:6]=S[6:9,3:6]=np.eye(3)
        return S
    raise ValueError(mode)


def fit_relative(times,uv,camera,t0,mode,depths=(4,8,16,24,32,48,64,100),sigma=1.5,h=.08):
    times,uv=np.asarray(times,float),np.asarray(uv,float)
    K,R,t=[np.asarray(camera[k],float) for k in ['K','R','t']]
    Dfull,g,scale=design(times,t0,True);S=parameter_map(mode);D=Dfull@S
    rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T;rays/=rays[:,2:3]

    def evaluate(theta):
        P=np.einsum('nij,j->ni',D,theta)+g;q=P@R.T+t
        hp=q@K.T;pred=hp[:,:2]/hp[:,2:3];res=pred-uv
        jq=(K[None,:2,:]*hp[:,2:3,None]-hp[:,:2,None]*K[None,2:3,:])/hp[:,2:3,None]**2
        J=np.einsum('nij,jk,nkl->nil',jq,R,D).reshape(-1,len(theta))
        return P,q,pred,res,J

    results=[]
    for depth in depths:
        seed=(rays*depth-t)@R
        theta=np.linalg.lstsq(D.reshape(-1,D.shape[-1]),(seed-g).ravel(),rcond=None)[0]
        if np.any(evaluate(theta)[1][:,2]<=.05):continue
        damping=1e-5
        for step in range(250):
            P,q,pred,res,J=evaluate(theta);cost,w=huber(res,sigma)
            sw=np.repeat(np.sqrt(w),2);JW=J*sw[:,None];rw=res.ravel()*sw
            H=JW.T@JW;delta=np.linalg.lstsq(H+damping*np.diag(np.maximum(np.diag(H),1e-8)),-JW.T@rw,rcond=None)[0]
            if np.linalg.norm(delta)<1e-11*(1+np.linalg.norm(theta)):break
            Pt,qt,predt,rt,Jt=evaluate(theta+delta);trial=huber(rt,sigma)[0]
            if np.all(qt[:,2]>.05) and np.isfinite(trial) and trial<cost:
                theta+=delta;damping=max(damping*.25,1e-12)
            else:
                damping=min(damping*10,1e12)
                if damping==1e12:break
        P,q,pred,res,J=evaluate(theta);loss,w=huber(res,sigma)
        results.append((float(2*loss),depth,theta.copy(),step+1))
    if not results:return {'status':'unknown_no_positive_seed','mode':mode}
    cost,depth,theta,steps=min(results,key=lambda r:r[0])
    P,q,pred,res,J=evaluate(theta);loss,w=huber(res,sigma)
    JW=J*np.repeat(np.sqrt(w),2)[:,None]
    _,sing,Vt=np.linalg.svd(JW,full_matrices=False)
    rank=int(np.linalg.matrix_rank(JW));condition=float(sing[0]/sing[-1]) if sing[-1]>0 else float('inf')
    sigma_hat=max(sigma,float(np.sqrt(np.sum(res**2)/max(1,2*len(uv)-len(theta)))))
    inv=np.divide(1.,sing**2,out=np.zeros_like(sing),where=sing>sing[0]*1e-14)
    cov=(Vt.T*inv)@Vt*sigma_hat**2
    full=S@theta;state=np.r_[full[:3],full[3:]/scale]
    # Differences cancel the nuisance P0.Z exactly, unlike absolute uncertainty.
    C=np.zeros((2,9));C[0,5]=h/scale;C[1,8]=h/scale
    L=C@S
    delta_z=np.array([h*state[5]+.5*9.81*h*h,h*state[8]-.5*9.81*h*h])
    delta_std=np.sqrt(np.maximum(0,np.diag(L@cov@L.T)))
    if rank<len(theta) or condition>=1e7:delta_std[:]=np.inf
    relative_positions=P[:,2]-state[2]
    return {'mode':mode,'n_parameters':len(theta),'state':state.tolist(),
            'robust_deviance':cost,'rms_euclidean_px':float(np.sqrt(np.mean(np.sum(res**2,axis=1)))),
            'condition':condition,'rank':rank,'positive_depth':bool(np.all(q[:,2]>.05)),
            'delta_before_m':float(delta_z[0]),'delta_after_m':float(delta_z[1]),
            'delta_std_m':delta_std.tolist(),'instantaneous_down_then_up':bool(state[5]<0<state[8]),
            'finite_step_down_then_up':bool(delta_z[0]<0<delta_z[1]),
            'relative_z_m':relative_positions.tolist(),'positions':P.tolist(),'predicted_uv':pred.tolist(),
            'best_initial_depth':depth,'steps':steps,'t0':float(t0),
            'seeds':[{'depth':r[1],'deviance':r[0],'steps':r[3]} for r in results]}


def judge_relative(fit,null,cfg):
    if 'state' not in fit:return {'status':'unknown','reasons':['no_positive_seed']}
    reasons=[]
    if not fit['positive_depth'] or fit['rank']<fit['n_parameters'] or fit['condition']>=cfg['maximum_condition']:
        reasons.append('geometry_unstable')
    if fit['rms_euclidean_px']>cfg['maximum_rms_px']:reasons.append('poor_motion_fit')
    gain=null['robust_deviance']-fit['robust_deviance']-(fit['n_parameters']-6)*np.log(2*len(fit['positions']))
    if gain<=0:reasons.append('no_penalized_break')
    if not fit['instantaneous_down_then_up'] or not fit['finite_step_down_then_up']:
        reasons.append('not_down_then_up')
    if not (fit['delta_before_m']+1.96*fit['delta_std_m'][0]<0 and
            fit['delta_after_m']-1.96*fit['delta_std_m'][1]>0):
        reasons.append('relative_direction_uncertain')
    return {'status':'relative_valley_needs_perturbation_check' if not reasons else 'unknown_or_not_valley',
            'reasons':reasons,'complexity_adjusted_gain':float(gain)}
