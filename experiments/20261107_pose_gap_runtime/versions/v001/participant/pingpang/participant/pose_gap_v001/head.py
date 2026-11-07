"""Portable NumPy implementation of the frozen 2123-parameter pose head."""
import json
from pathlib import Path
import numpy as np
from .features import person_features, pad_persons
from ..event_decision_v001 import trajectory_features

def rejection_mask(probabilities, has_pose):
    p=np.asarray(probabilities)
    valid=np.asarray(has_pose,dtype=bool)
    if p.shape != (len(valid),3) or not np.isfinite(p).all():
        raise ValueError('Invalid pose probabilities')
    return valid & (p[:,1]>.5)

class PoseHead:
    def __init__(self, weights):
        self.asset=json.loads(Path(weights).read_text(encoding='utf-8-sig')) if isinstance(weights,(str,Path)) else weights
        if self.asset['schema']!='pose_gap_numpy_head.v1' or self.asset['parameters']!=2123:
            raise ValueError('Unexpected pose head asset')
        self.normalization=self.asset['normalization']
        self.weights={k:np.asarray(v,dtype=np.float32) for k,v in self.asset['state_dict'].items()}
        expected={'trajectory.0.weight':(16,44),'trajectory.0.bias':(16,),
                  'person.0.weight':(12,57),'person.0.bias':(12,),
                  'head.0.weight':(16,40),'head.0.bias':(16,),
                  'head.2.weight':(3,16),'head.2.bias':(3,)}
        if set(self.weights)!=set(expected) or any(v.shape!=expected[k] or not np.isfinite(v).all() for k,v in self.weights.items()):
            raise ValueError('Invalid pose head parameters')

    def _linear(self,x,name):
        return x @ self.weights[name+'.weight'].T+self.weights[name+'.bias']

    def predict_features(self, summary44, persons, weights):
        summary=np.asarray(summary44)
        x=np.asarray(persons,dtype=np.float32);w=np.asarray(weights,dtype=np.float32)
        if summary.ndim!=2 or summary.shape[1]!=44 or x.ndim!=3 or x.shape!=(len(summary),w.shape[1],57) or w.shape!=x.shape[:2]:
            raise ValueError('Invalid pose feature shapes')
        if not (np.isfinite(x).all() and np.isfinite(w).all() and np.all((w>=0)&(w<=1))):
            raise ValueError('Invalid pose features/weights')
        if len(summary)==0:
            return dict(logits=np.zeros((0,3),dtype=np.float32),probabilities=np.zeros((0,3),dtype=np.float32),
                        has_pose=np.zeros(0,dtype=bool),reject=np.zeros(0,dtype=bool))
        z=trajectory_features.transform(summary,self.normalization)
        context=np.maximum(self._linear(z,'trajectory.0'),0.)
        encoded=np.maximum(self._linear(x,'person.0'),0.)*w[:,:,None]
        mean=encoded.sum(axis=1)/(1.+w.sum(axis=1,keepdims=True))
        maximum=np.concatenate((encoded,np.zeros((len(x),1,12),dtype=np.float32)),axis=1).max(axis=1)
        hidden=np.maximum(self._linear(np.concatenate((context,mean,maximum),axis=1),'head.0'),0.)
        logits=self._linear(hidden,'head.2')
        exponential=np.exp(logits-logits.max(axis=1,keepdims=True))
        probabilities=exponential/exponential.sum(axis=1,keepdims=True)
        has_pose=w.sum(axis=1)>0
        return dict(logits=logits,probabilities=probabilities,has_pose=has_pose,reject=rejection_mask(probabilities,has_pose))

    def predict(self, summary44, rows, persons):
        if len(rows)!=len(persons) or len(rows)!=len(summary44):
            raise ValueError('Pose batch length mismatch')
        values=[person_features(row,people or []) for row,people in zip(rows,persons)]
        x,w=pad_persons([v[0] for v in values],[v[1] for v in values])
        return self.predict_features(summary44,x,w)
