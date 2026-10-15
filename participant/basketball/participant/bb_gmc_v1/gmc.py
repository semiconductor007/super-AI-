"""Sparse-LK/RANSAC camera motion, inspired by BoT-SORT; RGB and XYAH adaptation."""
import cv2
import numpy as np

class CameraMotion:
    def __init__(self): self.previous=None; self.points=None; self.last_info={}
    def update(self,rgb,detections):
        h,w=rgb.shape[:2]; scale=4; image=cv2.cvtColor(cv2.resize(rgb,(w//scale,h//scale)),cv2.COLOR_RGB2GRAY)
        mask=np.zeros_like(image); mask[5:-5,5:-5]=255
        for d in detections:
            x1,y1,x2,y2=np.asarray(d[:4]/scale,int)
            mask[max(0,y1):min(mask.shape[0],y2+1),max(0,x1):min(mask.shape[1],x2+1)]=0
        current=cv2.goodFeaturesToTrack(image,maxCorners=500,qualityLevel=.01,minDistance=7,mask=mask,blockSize=3)
        H=np.eye(2,3,dtype=np.float64); info={'accepted':False,'reason':'first_or_insufficient','tracks':0,'inliers':0}
        if self.previous is not None and self.points is not None and len(self.points)>=12:
            following,status,error=cv2.calcOpticalFlowPyrLK(self.previous,image,self.points,None,winSize=(21,21),maxLevel=3)
            if following is not None:
                valid=status.reshape(-1)>0; prev=self.points[valid].reshape(-1,2); nxt=following[valid].reshape(-1,2)
                info['tracks']=len(prev)
                if len(prev)>=12:
                    matrix,inliers=cv2.estimateAffinePartial2D(prev,nxt,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=1000,confidence=.99)
                    if matrix is not None and inliers is not None and np.isfinite(matrix).all():
                        ratio=float(inliers.mean()); s=float(np.hypot(matrix[0,0],matrix[1,0])); angle=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
                        info.update(inliers=int(inliers.sum()),ratio=ratio,scale=s,angle_deg=angle)
                        if ratio>=.5 and .8<=s<=1.25 and abs(angle)<=8 and abs(matrix[0,2])<=w/scale*.15 and abs(matrix[1,2])<=h/scale*.15:
                            H=matrix.copy(); H[:,2]*=scale; info.update(accepted=True,reason='ok')
                        else: info['reason']='guard_rejected'
                    else: info['reason']='ransac_failed'
        self.previous=image; self.points=current; self.last_info={**info,'warp':H.tolist()}
        return H

def warp_tracks(tracks,H):
    """Apply a similarity transform to XYAH state without treating aspect as width."""
    R=np.asarray(H[:,:2],np.float64); shift=np.asarray(H[:,2],np.float64); s=float(np.sqrt(abs(np.linalg.det(R))))
    J=np.eye(8); J[np.ix_([0,1],[0,1])]=R; J[np.ix_([4,5],[4,5])]=R; J[3,3]=s; J[7,7]=s
    for track in tracks:
        if track.mean is None: continue
        track.mean=J@track.mean; track.mean[:2]+=shift
        track.covariance=J@track.covariance@J.T
