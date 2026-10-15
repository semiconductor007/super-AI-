import numpy as np

class Linear:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.coef=f['coef'].copy().reshape(444); self.intercept=float(f['intercept'])
            self.close_threshold=float(f['close_threshold']); self.feature_version=str(f['feature_version'])
    def predict_margin(self,X): return np.asarray(X,dtype=np.float32).reshape(-1,444)@self.coef+self.intercept

class ConfirmState:
    def __init__(self,threshold): self.threshold=float(threshold); self.low_streak=0
    def update(self,p_rf,margin):
        self.low_streak=self.low_streak+1 if p_rf<.52 and margin<self.threshold else 0
        return self.low_streak<3
