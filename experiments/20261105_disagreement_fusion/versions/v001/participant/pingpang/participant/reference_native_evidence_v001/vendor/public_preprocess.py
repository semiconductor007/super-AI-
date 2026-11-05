"""Exact original RGB arithmetic with reusable float64 scratch allocation."""
import cv2
import numpy as np
import torch

MEAN = np.asarray([.485,.456,.406],dtype=np.float64)
STD = np.asarray([.229,.224,.225],dtype=np.float64)

def prepare_table_tensor(rgb,resolution,scratch=None):
    resized=cv2.resize(rgb,resolution)
    if resized.dtype != np.uint8:
        # Preserve the original dtype-dependent first division for other inputs.
        x=(resized/255.-[.485,.456,.406])/[.229,.224,.225]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None],scratch
    if scratch is None or scratch.shape != resized.shape:
        scratch=np.empty(resized.shape,dtype=np.float64)
    # Keep three separate float64 operations and their original order.
    np.divide(resized,255.,out=scratch,dtype=np.float64)
    np.subtract(scratch,MEAN,out=scratch)
    np.divide(scratch,STD,out=scratch)
    # This owns new float32 storage; later scratch reuse cannot mutate the tensor.
    x=np.ascontiguousarray(scratch.transpose(2,0,1),dtype=np.float32)
    return torch.from_numpy(x)[None],scratch
