"""Portable random-forest inference using NumPy only; sklearn is training-only."""
import numpy as np

class Forest:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.roots=f['roots'].copy(); self.left=f['left'].copy(); self.right=f['right'].copy()
            self.feature=f['feature'].copy(); self.thresholds=f['thresholds'].copy(); self.prob=f['prob'].copy()
            self.feature_count=int(f['feature_count']); self.max_depth=int(f['max_depth'])
            self.close_threshold=float(f['close_threshold']); self.close_after=int(f['close_after'])
            self.feature_version=str(f['feature_version'])
        assert self.feature_count==478 and len(self.roots)==128
        assert self.close_after==3 and 0<=self.close_threshold<=1
    def predict_live(self,X):
        X=np.asarray(X,dtype=np.float32).reshape(-1,self.feature_count)
        out=[]
        for begin in range(0,len(X),256):
            block=X[begin:begin+256]; nodes=np.tile(self.roots,(len(block),1))
            for _ in range(self.max_depth+1):
                feature=self.feature[nodes]; active=feature>=0
                if not active.any(): break
                rows,cols=np.where(active); current=nodes[rows,cols]
                go_left=block[rows,feature[rows,cols]]<=self.thresholds[current]
                nodes[rows,cols]=np.where(go_left,self.left[current],self.right[current])
            assert np.all(self.feature[nodes]<0)
            out.extend(self.prob[nodes].mean(axis=1).tolist())
        return np.asarray(out,dtype=np.float64)

class GateState:
    def __init__(self,threshold,close_after=3):
        self.threshold=float(threshold); self.close_after=int(close_after); self.low_streak=0
    def update(self,prob_live):
        self.low_streak=self.low_streak+1 if prob_live<self.threshold else 0
        return self.low_streak<self.close_after
