"""Generic 478-dimensional image-only scene features; no IDs, frame index or GT input."""
import cv2
import numpy as np

FEATURE_VERSION='rgb_thumbnail_hsv_edges_v1_478'
def extract(frame_rgb):
    small=cv2.resize(frame_rgb,(160,90),interpolation=cv2.INTER_AREA)
    thumb=cv2.resize(small,(16,9),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()/255.
    hsv=cv2.cvtColor(small,cv2.COLOR_RGB2HSV)
    hist=[cv2.calcHist([hsv],[c],None,[bins],[0,end]).ravel()/float(160*90)
        for c,bins,end in [(0,12,180),(1,8,256),(2,8,256)]]
    edge=cv2.Canny(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),80,160)
    edge_grid=np.asarray([edge[y:y+30,x:x+40].mean()/255. for y in range(0,90,30) for x in range(0,160,40)],np.float32)
    values=small.astype(np.float32)/255.
    feature=np.concatenate([thumb,*hist,edge_grid,values.mean(axis=(0,1)),values.std(axis=(0,1))]).astype(np.float32)
    assert feature.shape==(478,) and np.isfinite(feature).all()
    return feature
